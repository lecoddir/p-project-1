"""Atomic whole-operation holds. Prices and balances are integer nano-USD."""
import contextvars
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
import sqlite3
from contextlib import contextmanager, closing
from pathlib import Path
from uuid import uuid4
from fastapi import HTTPException
from .policy import MODEL

active_job = contextvars.ContextVar("release_cost_job",default=None)
KST = timezone(timedelta(hours=9))
SCHEMA = """
CREATE TABLE service_limits(id INTEGER PRIMARY KEY CHECK(id=1), stopped INTEGER NOT NULL DEFAULT 0);
INSERT INTO service_limits VALUES(1,0);
CREATE TABLE cost_jobs(id TEXT PRIMARY KEY,owner INTEGER NOT NULL REFERENCES users(id),sid INTEGER NOT NULL,
 nid INTEGER,kind TEXT NOT NULL,units INTEGER NOT NULL,day TEXT NOT NULL,status TEXT NOT NULL,
 hold INTEGER NOT NULL,answer_max INTEGER NOT NULL,relation_max INTEGER NOT NULL,prices TEXT NOT NULL,graph_token TEXT,auth_fp TEXT NOT NULL REFERENCES auth_sessions(fingerprint));
CREATE INDEX cost_owner_day ON cost_jobs(owner,day);
CREATE UNIQUE INDEX cost_active_session ON cost_jobs(sid) WHERE status='active';
CREATE TABLE cost_calls(id INTEGER PRIMARY KEY,job TEXT NOT NULL REFERENCES cost_jobs(id),
 nid INTEGER NOT NULL,purpose TEXT NOT NULL,reserved INTEGER NOT NULL,status TEXT NOT NULL,
 input_tokens INTEGER,output_tokens INTEGER,cached_tokens INTEGER,amount INTEGER,request_sha256 TEXT NOT NULL);
CREATE INDEX call_repeat ON cost_calls(nid,purpose,request_sha256,status);
"""
def dbpath():
    from app import config
    return config.DB_PATH

@contextmanager
def transaction(path=None):
    with closing(sqlite3.connect(path or dbpath(),timeout=10)) as c:
        c.row_factory=sqlite3.Row
        c.execute("PRAGMA foreign_keys=ON")
        with c:
            c.execute("BEGIN IMMEDIATE")
            yield c

def settings(fake):
    try:
        p=json.loads(os.environ["LTM_SERVICE_PRICES"])
        keys={"model","input","output","cached","input_ceiling","cap","expires","synthetic"}
        if set(p)!=keys or p["model"]!=MODEL or p["synthetic"] is not fake:
            raise ValueError()
        if any(type(p[k]) is not int or not 0<p[k]<=10**12 for k in ("cap","input","output","cached")):
            raise ValueError()
        if type(p["input_ceiling"]) is not int or not 120000<=p["input_ceiling"]<=10000000 or p["cached"]>p["input"]:
            raise ValueError()
        if datetime.fromisoformat(p["expires"])<=datetime.now(timezone.utc):
            raise ValueError()
        return p
    except (ValueError,KeyError,TypeError):
        raise HTTPException(503,"유효한 서비스 가격표 및 운영 예산이 필요합니다.") from None

def day():
    return datetime.now(KST).date().isoformat()

def limit(name, default):
    try:
        value=int(os.getenv(name,default))
        if 0<value<=100000: return value
    except ValueError:
        pass
    raise HTTPException(503,"이용 한도 설정을 확인해 주세요.")

def check_demo_allocation(c, owner, requested):
    raw = os.getenv("LTM_DEMO_ALLOCATION")
    if raw is None:
        return
    try:
        policy = json.loads(raw)
        ids = policy["validation_owner_ids"]
        if not isinstance(ids, list) or not 1 <= len(ids) <= 15 or any(type(i) is not int or i <= 0 for i in ids):
            raise ValueError
        cap = policy["validation_nano_usd" if owner in ids else "operations_nano_usd"]
        if type(cap) is not int or cap <= 0:
            raise ValueError
    except (KeyError, ValueError, TypeError):
        raise HTTPException(503, "시연 예산 배분 설정을 확인해 주세요.") from None
    placeholders = ",".join("?" for _ in ids)
    comparison = "IN" if owner in ids else "NOT IN"
    predicate = f"j.owner {comparison} ({placeholders})"
    held = c.execute(f"SELECT coalesce(sum(j.hold),0) FROM cost_jobs j WHERE {predicate}", ids).fetchone()[0]
    spent = c.execute(f"SELECT coalesce(sum(coalesce(c.amount,c.reserved)),0) FROM cost_calls c "
                      f"JOIN cost_jobs j ON j.id=c.job WHERE {predicate}", ids).fetchone()[0]
    if held + spent + requested > cap:
        raise HTTPException(429, "해당 이용 그룹의 남은 시연 예산이 부족합니다.")


def reserve(c,owner,sid,kind,units,fake,fingerprint):
    if not c.in_transaction:
        raise RuntimeError("transaction_required")
    from .accounts import lookup
    user=lookup(c,fingerprint)
    if not user or user["id"]!=owner: raise HTTPException(401,"로그인이 필요합니다.")
    if (dbpath().parent/".restore-hold").exists():
        raise HTTPException(503,"복원된 원장의 비용 대조가 필요합니다.")
    p=settings(fake)
    if c.execute("SELECT stopped FROM service_limits").fetchone()[0]:
        raise HTTPException(503,"AI 요청이 일시 중지되었습니다.")
    if not c.execute("""SELECT 1 FROM sessions s JOIN users u ON u.id=s.user_id
           WHERE s.id=? AND u.id=? AND u.active=1""",(sid,owner)).fetchone():
        raise HTTPException(404,"대상을 찾을 수 없습니다.")
    used=c.execute("SELECT coalesce(sum(units),0) FROM cost_jobs WHERE owner=? AND day=?",(owner,day())).fetchone()[0]
    if units+used>limit("LTM_DAILY_UNITS",20):
        raise HTTPException(429,"오늘의 AI 이용 한도에 도달했습니다.")
    running=c.execute("""SELECT count(*),count(CASE WHEN owner=? THEN 1 END),
            count(CASE WHEN sid=? THEN 1 END) FROM cost_jobs WHERE status='active'""",(owner,sid)).fetchone()
    if running[0]>=limit("LTM_GLOBAL_ACTIVE",1) or running[1]>=limit("LTM_USER_ACTIVE",1) or running[2]:
        raise HTTPException(409,"진행 중인 분석이 끝나면 다시 시도해 주세요.")
    # The model context window bounds billing independently of the local serialized-input guard.
    billing_tokens = p["input_ceiling"] if fake else max(p["input_ceiling"], 1_050_000)
    answer=billing_tokens*p["input"]+1024*p["output"]
    relation=billing_tokens*p["input"]+8192*p["output"]
    # Two semantic decisions plus the frozen engine's one shared communication retry.
    total=units*relation*3+(answer if kind=="ask" else 0)
    used=c.execute("SELECT coalesce(sum(hold),0) FROM cost_jobs").fetchone()[0]
    billed=c.execute("SELECT coalesce(sum(coalesce(amount,reserved)),0) FROM cost_calls").fetchone()[0]
    if used+billed+total>p["cap"]:
        raise HTTPException(429,"남은 운영 예산이 부족합니다.")
    check_demo_allocation(c,owner,total)
    job=uuid4().hex
    c.execute("INSERT INTO cost_jobs VALUES(?,?,?,?,?,?,?,?,?,?,?,?,NULL,?)",
              (job,owner,sid,None,kind,units,day(),"active",total,answer,relation,json.dumps(p),fingerprint))
    return job

def bind(job,nid):
    with transaction() as c:
        ok=c.execute("""UPDATE cost_jobs SET nid=? WHERE id=? AND status='active' AND EXISTS
         (SELECT 1 FROM nodes n JOIN sessions s ON s.id=n.session_id
          WHERE n.id=? AND s.id=cost_jobs.sid AND s.user_id=cost_jobs.owner)""",(nid,job,nid))
        if not ok.rowcount: raise RuntimeError("invalid_work_owner")

def admit(path,job,nid,purpose,body):
    with transaction(path) as c:
        j=c.execute("""SELECT j.* FROM cost_jobs j JOIN sessions s ON j.sid=s.id AND s.user_id=j.owner
              JOIN users u ON u.id=j.owner AND u.active=1 JOIN nodes n ON n.session_id=s.id AND n.id=j.nid
              WHERE j.id=? AND j.nid=? AND j.status='active'""",(job,nid)).fetchone()
        if not j or (Path(path).parent/".restore-hold").exists() or c.execute("SELECT stopped FROM service_limits").fetchone()[0]:
            raise RuntimeError("request_not_authorized")
        answer=purpose=="answer_only"
        if answer:
            from .accounts import lookup
            if not lookup(c,j["auth_fp"]): raise RuntimeError("answer_session_revoked")
        if purpose not in ("answer_only","evidence","verification") or (answer and j["kind"]!="ask"):
            raise RuntimeError("unexpected_purpose")
        if body.get("model")!=MODEL or body.get("max_output_tokens")!=(1024 if answer else 8192):
            raise RuntimeError("profile_mismatch")
        p=json.loads(j["prices"])
        if datetime.fromisoformat(p["expires"])<=datetime.now(timezone.utc):
            raise RuntimeError("price_expired")
        count,uncertain=c.execute("""SELECT count(*),count(CASE WHEN status IN ('intent','unknown') THEN 1 END)
                FROM cost_calls WHERE job=? AND nid=? AND (purpose='answer_only')=?""",(job,nid,answer)).fetchone()
        if count >= (1 if answer else 3) or uncertain: raise RuntimeError("attempt_not_authorized")
        encoded=json.dumps(body,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()
        # Also reject an oversized serialized request before intent, without cropping the model input.
        entries=len(body["input"]) if isinstance(body.get("input"),list) else 1
        if len(encoded)+4096+64*entries>p["input_ceiling"]:
            raise RuntimeError("unfunded_input_bound")
        signature=hashlib.sha256(encoded).hexdigest()
        if c.execute("""SELECT 1 FROM cost_calls WHERE nid=? AND purpose=? AND request_sha256=?
                       AND status IN ('unknown','intent')""",(nid,purpose,signature)).fetchone():
            raise RuntimeError("unconfirmed_prior_send")
        amount=j["answer_max" if answer else "relation_max"]
        if amount>j["hold"]: raise RuntimeError("hold_exhausted")
        c.execute("UPDATE cost_jobs SET hold=hold-? WHERE id=?",(amount,job))
        return c.execute("INSERT INTO cost_calls(job,nid,purpose,reserved,status,request_sha256) VALUES(?,?,?,?,'intent',?)",
                         (job,nid,purpose,amount,signature)).lastrowid

def settle(path,call,usage):
    with transaction(path) as c:
        row=c.execute("SELECT c.reserved,j.prices FROM cost_calls c JOIN cost_jobs j ON j.id=c.job WHERE c.id=? AND c.status='intent'",(call,)).fetchone()
        if not row: raise RuntimeError("duplicate_settlement")
        p=json.loads(row["prices"])
        u=usage or {}
        i,o=u.get("input_tokens"),u.get("output_tokens")
        cached=(u.get("input_tokens_details") or {}).get("cached_tokens")
        if any(type(x) is not int or x<0 for x in (i,o,cached)) or cached>i:
            # A received response without full billing data can finish; retain its entire reservation.
            known=[x if type(x) is int and 0<=x<2**63 else None for x in (i,o,cached)]
            c.execute("""UPDATE cost_calls SET status='usage_missing',input_tokens=?,output_tokens=?,
                      cached_tokens=? WHERE id=?""",(*known,call))
            return
        amount=(i-cached)*p["input"]+cached*p["cached"]+o*p["output"]
        if amount>row["reserved"]: c.execute("UPDATE service_limits SET stopped=1")
        c.execute("""UPDATE cost_calls SET status='settled',input_tokens=?,output_tokens=?,cached_tokens=?,
                     amount=? WHERE id=?""",(i,o,cached,amount,call))

def uncertain(path,call):
    with transaction(path) as c:
        c.execute("UPDATE cost_calls SET status='unknown' WHERE id=? AND status='intent'",(call,))

def finish(job,status):
    with transaction() as c:
        c.execute("""UPDATE cost_jobs SET hold=0,status=?,units=CASE WHEN nid IS NULL
                 AND NOT EXISTS(SELECT 1 FROM cost_calls WHERE job=cost_jobs.id) THEN 0 ELSE units END
                 WHERE id=? AND status='active'""",(status,job))
        c.execute("UPDATE cost_calls SET status='unknown' WHERE job=? AND status='intent'",(job,))

def recover(c):
    c.execute("UPDATE cost_calls SET status='unknown' WHERE status='intent'")
    c.execute("UPDATE cost_jobs SET hold=0,status='interrupted' WHERE status='active'")

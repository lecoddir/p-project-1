"""Bounded transport for the frozen 5-B2 run, with its own persistent ledger."""
import asyncio
import json
import os
from pathlib import Path
import sqlite3
import time
from datetime import datetime, timezone

from .process_guard import GuardedProcess, GuardTimeout, clean_environment
from app.providers.openai_client import MODEL, Settings, official_sdk, usage_fields, classify_error
from app.providers.response_diagnostics import http_details, request_id

BACKEND = Path(__file__).resolve().parents[1]
RUN_NAME = "20261205_222055_5b2_parser"
RUN = (BACKEND.parents[1] if BACKEND.parent.name=="inference"
       else BACKEND.parents[1]/"_project_control"/"development_runs"/RUN_NAME)
PREFLIGHT_LIMIT = 24
ENGINES = ("baseline_openai_replay","ecp_v1","mhrp_v1","gasp_v1")
def stamp():
    return datetime.now(timezone.utc).isoformat()

def connect():
    con=sqlite3.connect(RUN/"budget.sqlite",timeout=5)
    con.row_factory=sqlite3.Row
    con.execute("""CREATE TABLE IF NOT EXISTS attempts
        (id INTEGER PRIMARY KEY, method TEXT, phase TEXT, engine TEXT, sid TEXT, tid TEXT,
        purpose TEXT, started TEXT, bound INTEGER, output_limit INTEGER, reserve_nano INTEGER,
        status TEXT, request_id TEXT, usage TEXT, http_status INTEGER, http_diagnostics TEXT)""")
    return con

def reserve(method,phase,engine,sid,tid,purpose,body):
    if method not in ("GET","POST") or phase not in ("preflight","comparison"):
        raise ValueError("invalid operation")
    bound=0 if method=="GET" else 256+len(json.dumps(body,ensure_ascii=False,separators=(",",":")).encode())
    cap=0 if method=="GET" else body["max_output_tokens"]
    if bound>120000 or cap>8192:raise ValueError("request size")
    # Nano-USD. Undiscounted input plus highest cache-write fee, full output.
    cost=350*bound+500*cap
    with connect() as c:
        c.execute("BEGIN IMMEDIATE")
        n,g,s,total=c.execute("""SELECT count(*) FILTER(WHERE method='POST'),count(*) FILTER(WHERE method='GET'),
          count(*) FILTER(WHERE method='POST' AND phase='preflight'),coalesce(sum(reserve_nano),0) FROM attempts
          WHERE status!='missing_credentials'""").fetchone()
        prior=c.execute("SELECT purpose,status FROM attempts WHERE phase=? AND engine=? AND sid=? AND tid=? AND status!='missing_credentials'",(phase,engine,sid,tid)).fetchall()
        matching=[r for r in prior if r["purpose"]==purpose]
        if matching and (len(matching)>1 or matching[-1]["status"] not in ("rate_limit","network_error","server_error")
                         or len(prior)>len(set(r["purpose"] for r in prior))):
            raise RuntimeError("duplicate_or_retry_limit")
        if (method=="GET" and g>=1 or method=="POST" and (n>=800 or phase=="preflight" and s>=PREFLIGHT_LIMIT)
                or cost+total>10_000_000_000):raise RuntimeError("budget_exhausted")
        return c.execute("INSERT INTO attempts(method,phase,engine,sid,tid,purpose,started,bound,output_limit,reserve_nano,status) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (method,phase,engine,sid,tid,purpose,stamp(),bound,cap,cost,"reserved_before_dispatch")).lastrowid

def provider_worker(channel,_):
    msg=channel.recv()
    async def send():
        key=os.environ.get("OPENAI_API_KEY")
        if not key:return {"status":"missing_credentials","sent":False}
        sdk=official_sdk(Settings(key))
        try:
            if msg["method"]=="GET":
                obj=await sdk.models.retrieve(MODEL)
                return {"status":"ok" if obj.id==MODEL else "model_mismatch","request_id":request_id(getattr(obj,"_request_id",None))}
            obj=await sdk.responses.create(**msg["body"],service_tier="default")
            raw=obj.model_dump()
            rid=request_id(getattr(obj,"_request_id",None))
            return {"status":"ok" if obj.model==MODEL or obj.model.startswith(MODEL+"-") else "model_mismatch",
                    "request_id":rid,"usage":usage_fields(raw),
                    "response":{**{k:raw.get(k) for k in ("status","output","usage","model")},"request_id":rid}}
        except Exception as e:
            details=http_details(e)
            return {"status":classify_error(e,msg["method"]).category,"http_status":getattr(e,"status_code",None),
                    "request_id":details["request_id"],"http_diagnostics":details}
        finally:await sdk.close()
    channel.send(asyncio.run(send()))

async def dispatch(method,phase,engine,sid,tid,purpose,body=None):
    from .replay_controller import _OutputLease
    if BACKEND != RUN/"inference/backend" or RUN.name!=RUN_NAME:
        raise RuntimeError("dispatch_requires_frozen_inference_root")
    if method=="POST" and engine not in ENGINES[1:]:
        raise ValueError("5B2 requires a proposed engine")
    gate = RUN/("preflight_pass.json" if phase=="comparison" else "offline_pass.json")
    if not gate.is_file() or json.loads(gate.read_bytes()).get("passed") is not True:
        raise RuntimeError("experiment_gate_closed")
    with _OutputLease(RUN/"transport"):
        deadline=time.monotonic()+30
        if (RUN/"budget_stop.json").exists():
            raise RuntimeError("budget_exhausted")
        try:
            i=reserve(method,phase,engine,sid,tid,purpose,body)
        except RuntimeError as exc:
            if str(exc)=="budget_exhausted":
                (RUN/"budget_stop.json").write_text(json.dumps({"at":stamp(),"phase":phase,"engine":engine,"session":sid,"turn":tid}),encoding="utf8")
            raise
        env=clean_environment()
        if os.environ.get("OPENAI_API_KEY"):env["OPENAI_API_KEY"]=os.environ["OPENAI_API_KEY"]
        guard=GuardedProcess(target="evaluation.development_live:provider_worker",env=env,cwd=BACKEND,deadline=deadline)
        try:
            guard.start()
            result=await guard.request({"method":method,"body":body},timeout=max(.001,deadline-time.monotonic()))
        except GuardTimeout:
            result={"status":"timeout","http_diagnostics":{"deadline":"guarded_request"}}
        finally:guard.close()
        with connect() as c:
            c.execute("UPDATE attempts SET status=?,request_id=?,usage=?,http_status=?,http_diagnostics=? WHERE id=?",
                      (result["status"],result.get("request_id"),json.dumps(result.get("usage")),result.get("http_status"),
                       json.dumps(result.get("http_diagnostics")),i))
        return result


def turn_usage(mode,engine,sid,tid):
    with connect() as c:
        rows=c.execute("SELECT * FROM attempts WHERE phase=? AND engine=? AND sid=? AND tid=? AND status!='missing_credentials' ORDER BY id",
            ("preflight" if mode=="5a" else "comparison",engine,sid,tid)).fetchall()
    attempts=[{**dict(r),**(json.loads(r["usage"] or "null") or {}),"requested_model":MODEL} for r in rows]
    return {"provider":"openai","attempts":attempts,"paid_requests":len(attempts),
            "unknown_usage":any(r.get("input_tokens") is None or r.get("output_tokens") is None for r in attempts)}


async def relay(mode,engine,sid,tid,event,emit,turn_deadline,operation):
    from app.providers.openai_client import OpenAIClient, ProviderError, _strict_json, validate_metadata
    stage=event["event"]
    phase="preflight" if mode=="5a" else "comparison"
    async def request(body):
        limit=min(turn_deadline,time.monotonic()+30,event.get("deadline",turn_deadline))
        await emit("request_started",deadline=limit,stage=stage,session_id=sid,turn_id=tid)
        try:
            return await dispatch("POST",phase,engine,sid,tid,stage,body)
        finally:
            await emit("request_returned",deadline=turn_deadline,**operation)

    if stage=="metadata" and engine==ENGINES[0]:
        class Metadata(OpenAIClient):
            async def _structured(self,purpose,system,messages,schema,*,max_output=1024,stream=False):
                body={"model":MODEL,"input":messages,"instructions":system,"text":{"format":{
                    "type":"json_schema","name":purpose,"strict":True,"schema":schema}},
                    "reasoning":{"effort":"none"},"store":False,"background":False,"max_output_tokens":1024,"stream":False}
                r=await request(body)
                if r["status"] in ("rate_limit","network_error","server_error"):
                    r=await request(body)
                if r["status"]!="ok":return {}
                response=r["response"]
                if response["status"]!="completed":return {}
                try:
                    parts=[v["text"] for m in response["output"] for v in m.get("content",[]) if v["type"]=="output_text"]
                    metadata=validate_metadata(_strict_json("".join(parts)))
                except (ValueError,ProviderError):return {}
                return {**metadata,"usage":turn_usage(mode,engine,sid,tid)}
        return await Metadata(Settings("transport-isolated")).metadata(*event["args"],**event["kwargs"])
    if engine not in ENGINES[1:] or stage not in ("evidence","verification"):
        raise ValueError("unexpected live callback")
    r=await request(event["body"])
    if r["status"] in ("rate_limit","network_error","server_error"):return {"kind":"transient"}
    if r["status"]!="ok":
        return {"kind":"error","category":"provider_"+r["status"],
                "details":{**(r.get("http_diagnostics") or {}),"http_status":r.get("http_status")}}
    return {"kind":"response","value":r["response"]}


async def replay(mode,engine,sid):
    from .dataset_loader import load_inputs
    from .replay_controller import guarded_replay
    from .runner import factory_spec
    root=BACKEND.parent/"fixture/inputs"
    if mode not in ("5a","5b") or engine not in ENGINES[1:]:raise ValueError("unapproved live engine or phase")
    load_inputs(root,session_ids=[sid],mode=mode)
    if mode=="5b" and not (RUN/"preflight_pass.json").exists():raise ValueError("preflight required")
    dest=RUN/mode/engine/sid
    options={"input_dir":str(root),"output_dir":str(dest),"engine_id":engine,
        "engine_factory":factory_spec(None,engine,False,{}),"session_ids":[sid],"offline":False,"mode":mode,
        "config":{"uses_local_onnx":engine!="ecp_v1"},"resume":(dest/"prediction_manifest.json").exists(),
        "turn_timeout":120,"run_timeout":900,"init_timeout":120}
    return await guarded_replay(options)


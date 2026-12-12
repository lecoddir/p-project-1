"""Atomic service graph writes. Edges are authoritative, condition events belong to the original turn."""
import json
import time

from . import db, layout, textutil
from .graph_engines.interface import EngineRequest, Turn
from .graph_engines.proposed.retrieval import digest
from .graph_engines.proposed.evidence import Invalid
from .graph_engines.proposed.state import add_conditions, condition_input
from .graph_engines.validation import validate_result


def tid(seq):
    return f"T{seq:02d}"


def locked(conn, nid):
    return conn.execute("SELECT 1 FROM edges WHERE target_id=? AND locked=1",(nid,)).fetchone() is not None


def graph_status(node, edges):
    if edges:
        return "resolved"
    return "pending" if node["graph_status"] == "pending" else "error"


def read_context(conn, nid):
    node = dict(conn.execute("SELECT * FROM nodes WHERE id=?", (nid,)).fetchone())
    sid = node["session_id"]
    engine = conn.execute("SELECT engine_id FROM sessions WHERE id=?", (sid,)).fetchone()[0]
    rows = conn.execute("""SELECT id,seq,question,answer,graph_status,state FROM nodes WHERE session_id=? AND seq<?
        AND answer!='' AND state!='error' ORDER BY seq""",(sid,node["seq"])).fetchall()
    if any(row["state"] != "done" for row in rows):
        raise db.SessionBusy("이전 문답 분석이 진행 중입니다.")
    ids = {r["id"]:tid(r["seq"]) for r in rows}
    edges = {key:[] for key in ids}
    for edge in conn.execute("""SELECT e.target_id,e.source_id FROM edges e JOIN nodes n ON n.id=e.target_id
        WHERE n.session_id=? AND n.seq<? ORDER BY n.seq,CASE e.kind WHEN 'primary' THEN 0 ELSE 1 END,e.id""",(sid,node["seq"])):
        if edge["target_id"] in edges:
            edges[edge["target_id"]].append("ROOT" if edge["source_id"] is None else ids[edge["source_id"]])
    records = {r["node_id"]:r for r in conn.execute("""SELECT g.node_id,g.conditions,g.engine_id FROM service_graph_records g JOIN nodes n ON n.id=g.node_id
        WHERE n.session_id=? AND n.seq<?""",(sid,node["seq"]))}
    prefix, graph, events = [], [], []
    for row in rows:
        n=row["id"]; turn_id=ids[n]; rec=records.get(n)
        if rec and rec["engine_id"] != engine:
            raise ValueError("foreign_service_state")
        prefix.append(dict(session_id=str(sid),turn_id=turn_id,question=row["question"],answer=row["answer"]))
        graph.append(dict(session_id=str(sid),turn_id=turn_id,engine_id=engine,
                          status=graph_status(row,edges[n]),parents=edges[n]))
        events.append(json.loads(rec["conditions"]) if rec else [])
    quote = None
    if node["quote_node_id"] in ids and node["quote_text"]:
        quote={"turn_id":ids[node["quote_node_id"]],"text":node["quote_text"]}
    raw=dict(session_id=str(sid),turn_id=tid(node["seq"]),question=node["question"],answer=node["answer"],
             prefix=prefix,previous_graph=graph,quote=quote)
    last=conn.execute("SELECT checkpoint FROM service_graph_records WHERE node_id=?",(rows[-1]["id"],)).fetchone() if rows else None
    state=json.loads(last["checkpoint"]) if last and last["checkpoint"] else None
    return dict(request=raw,events=events,previous=state,engine=engine,run_id=f"service/{sid}/{engine}",
                signature=digest([raw,events,engine]))


def cached_passages(conn, node):
    # Keep RPC below its framing limit. Older optional blocks can always be regenerated locally.
    size = 0
    result = {}
    for row in conn.execute("""SELECT n.seq,g.search_block FROM service_graph_records g JOIN nodes n ON n.id=g.node_id
            WHERE n.session_id=? AND n.seq<? AND g.search_block IS NOT NULL ORDER BY n.seq DESC""",
            (node["session_id"],node["seq"])):
        size += len(row["search_block"])
        if size > 4*1024*1024:
            break
        result[tid(row["seq"])] = json.loads(row["search_block"])
    return result


def request_from(raw):
    return EngineRequest(raw["session_id"],raw["turn_id"],raw["question"],raw["answer"],
        prefix=tuple(Turn(**r) for r in raw["prefix"]),previous_graph=tuple(raw["previous_graph"]),
        quote=raw.get("quote"),metadata_mode="service")


def begin(nid, token):
    with db.manual_graph_edit():
        with db.connect() as conn:
            node=db.get_node(nid)
            if not node or not node["answer"]:
                raise ValueError("missing_complete_answer")
            sid=node["session_id"]
            is_manual=locked(conn,nid)
            if is_manual and conn.execute("SELECT 1 FROM service_graph_records WHERE node_id=?",(nid,)).fetchone():
                db.finish_locked_analysis(nid,connection=conn)
                conn.execute("""UPDATE nodes SET graph_work_due=0 WHERE id=? AND NOT EXISTS
                    (SELECT 1 FROM service_graph_jobs WHERE node_id=?)""", (nid,nid))
                return None
            if conn.execute("SELECT 1 FROM service_graph_jobs WHERE session_id=?",(sid,)).fetchone():
                raise db.SessionBusy("이미 분석 중인 문답이 있어요.")
            if conn.execute("SELECT 1 FROM nodes WHERE session_id=? AND id!=? AND graph_work_due=1",(sid,nid)).fetchone():
                raise db.SessionBusy("이 대화의 다른 문답을 처리하고 있어요.")
            context=read_context(conn,nid)
            context["passages"]=cached_passages(conn,node)
            rec=conn.execute("SELECT * FROM service_graph_records WHERE node_id=?",(nid,)).fetchone()
            undo={"edges":db.edges_for_target(nid),"record":dict(rec) if rec else None,
                  "fields":{k:node[k] for k in ("graph_status","error","judge_ms","judge_detail","title","summary","pos_x","pos_y")}}
            conn.execute("INSERT INTO service_graph_jobs(session_id,node_id,token,undo) VALUES(?,?,?,?)",
                         (sid,nid,token,json.dumps(undo,ensure_ascii=False)))
            if not is_manual: db.update_node(nid,connection=conn,state="analyzing")
            return context


def install_parents(conn, node, parents, *, manual):
    sid,nid=node["session_id"],node["id"]
    conn.execute("DELETE FROM edges WHERE target_id=?",(nid,))
    for i,parent in enumerate(parents):
        conn.execute("""INSERT INTO edges (session_id,source_id,target_id,kind,relation,origin,status,locked,created_at)
            VALUES(?,?,?,?,?,?,'ok',?,?)""",(sid,parent,nid,"ref" if i else "primary",
            "new_topic" if parent is None else "compare" if i else "elaborate",
            "user" if manual else "judge",int(manual),db.now()))


def save_record(conn,nid,engine,events,extraction,checkpoint,passage):
    conn.execute("""INSERT INTO service_graph_records(node_id,engine_id,conditions,extraction,checkpoint,search_block)
        VALUES(?,?,?,?,?,?) ON CONFLICT(node_id) DO UPDATE SET engine_id=excluded.engine_id,
        conditions=excluded.conditions,extraction=excluded.extraction,checkpoint=excluded.checkpoint,search_block=excluded.search_block""",
        (nid,engine,json.dumps(events,ensure_ascii=False),extraction,
         json.dumps(checkpoint,ensure_ascii=False) if checkpoint else None,json.dumps(passage) if passage else None))


def check_condition_timeline(conn, node, current, delta):
    """An earlier reanalysis may fill a gap only if every later accepted event still replays."""
    ledger = []
    req = request_from(current["request"])
    for turn, events in zip(req.prefix, current["events"], strict=True):
        ledger = add_conditions(ledger, events, turn)
    ledger = add_conditions(ledger, delta, req)
    later = conn.execute("""SELECT n.seq,n.question,n.answer,g.conditions FROM nodes n
        JOIN service_graph_records g ON g.node_id=n.id WHERE n.session_id=? AND n.seq>?
        AND g.conditions!='[]' ORDER BY n.seq""", (node["session_id"],node["seq"]))
    for row in later:
        turn = Turn(req.session_id,tid(row["seq"]),row["question"],row["answer"])
        ledger = add_conditions(ledger,json.loads(row["conditions"]),turn)


def apply(nid,token,context,result,deadline,started):
    """Check the graph actually used, user locks, and write graph, events and processing state together."""
    with db.manual_graph_edit():
        with db.connect() as conn:
            job=conn.execute("SELECT * FROM service_graph_jobs WHERE token=? AND node_id=?",(token,nid)).fetchone()
            if not job: raise ValueError("obsolete_service_job")
            current=read_context(conn,nid)
            node=db.get_node(nid)
            is_manual=locked(conn,nid)
            stale=current["signature"]!=context["signature"]
            req=request_from(context["request"])
            if validate_result(result,req) or result["engine_id"]!=context["engine"]:
                raise ValueError("invalid_service_result")
            status=result["status"]; diag=result["diagnostics"]
            code=diag.get("error_code")
            prior_rec=json.loads(job["undo"])["record"]
            extraction=diag["condition_status"]
            delta=[condition_input(x) for x in result["next_state"].get("ledger",[]) if x["source_turn"]==req.turn_id]
            state=result["next_state"]
            if stale:
                status,code,state="pending","prior_graph_changed",None
            # Immutable original Q/A: never remove or duplicate already validated condition events on reanalysis.
            if prior_rec and prior_rec["extraction"]=="verified" and json.loads(prior_rec["conditions"]):
                previous_events=json.loads(prior_rec["conditions"])
                if previous_events!=delta:
                    state=None
                delta,extraction=previous_events,"verified"
            elif delta:
                try:
                    check_condition_timeline(conn,node,current,delta)
                except Invalid:
                    delta,extraction,state=[],"rejected",None
            if is_manual:
                status,code,state="manual",None,None
            else:
                ids={tid(r["seq"]):r["id"] for r in conn.execute(
                    "SELECT id,seq FROM nodes WHERE session_id=? AND seq<?",(node["session_id"],node["seq"]))}
                parents=[None if p=="ROOT" else ids[p] for p in result["parents"]] if status=="resolved" else []
                install_parents(conn,node,parents,manual=False)
            save_record(conn,nid,context["engine"],delta,extraction,state,result.get("service_passage"))
            public={"graph_engine":{"engine_id":context["engine"],"status":status,
                "error_code":code,"condition_status":extraction,"semantic_call_count":diag["semantic_call_count"],
                "transport_retry_count":diag["transport_retry_count"],"restore":diag.get("service_restore"),
                "restored_passages":diag.get("restored_passages",0),
                "provider":result["usage"].get("provider"),"usage":result["usage"].get("service_usage")}}
            fields=dict(state="done",graph_status=status,error="관계 모델 요청 또는 출력 검증에 실패했어요." if status=="error" else None,
                        judge_detail=public,judge_ms=round((time.monotonic()-started)*1000,1))
            if not node["title"]: fields["title"]=textutil.fallback_title(node["question"])[:60]
            if not node["summary"]: fields["summary"]=textutil.first_sentence(node["answer"])[:120]
            if node["pos_x"] is None:
                edge=conn.execute("""SELECT p.pos_x,p.pos_y FROM edges e JOIN nodes p ON e.source_id=p.id
                    WHERE e.target_id=? AND e.kind='primary'""",(nid,)).fetchone()
                session=db.get_session(node["session_id"])
                anchor=(edge[0],edge[1],"qa") if edge and edge[0] is not None else (session["center_x"],session["center_y"],"center")
                fields["pos_x"],fields["pos_y"]=layout.place_below(anchor,db.occupied_boxes(node["session_id"],exclude_node=nid))
            db.update_node(nid,connection=conn,**fields)
            db.touch_session(node["session_id"])
            undo = json.loads(job["undo"])
            undo["written"] = {k:fields[k] for k in ("title","summary","pos_x","pos_y") if k in fields}
            conn.execute("UPDATE service_graph_jobs SET applied=1,undo=? WHERE token=?",(json.dumps(undo),token))
            if time.monotonic()>=deadline: raise TimeoutError("service_save_deadline")


def restore_failed(conn,job,reason):
    nid=job["node_id"]; undo=json.loads(job["undo"])
    manual=locked(conn,nid)
    if job["applied"]:
        conn.execute("DELETE FROM service_graph_records WHERE node_id=?",(nid,))
        rec=undo["record"]
        if rec:
            conn.execute("INSERT INTO service_graph_records(node_id,engine_id,conditions,checkpoint,extraction,search_block) VALUES(?,?,?,?,?,?)",
                         tuple(rec.get(k) for k in ("node_id","engine_id","conditions","checkpoint","extraction","search_block")))
        if not manual:
            conn.execute("DELETE FROM edges WHERE target_id=?",(nid,))
            for edge in undo["edges"]:
                keys=list(edge)
                conn.execute(f"INSERT INTO edges ({','.join(keys)}) VALUES ({','.join('?' for k in keys)})",
                             [edge[k] for k in keys])
    prior=undo["fields"]
    fields={k:prior[k] for k in ("graph_status","error","judge_ms","judge_detail")}
    if manual:
        fields.update(graph_status="manual",error=None)
    elif not fields["graph_status"]:
        fields.update(graph_status="error",error="관계 분석이 중단됐어요.",judge_detail={"graph_engine":{"status":"error","error_code":reason}})
    node=conn.execute("SELECT * FROM nodes WHERE id=?",(nid,)).fetchone()
    for k,v in undo.get("written",{}).items():
        if node[k]==v and k in prior and not (manual and k in ("pos_x","pos_y")):
            fields[k]=prior[k]
    db.update_node(nid,connection=conn,state="done",graph_work_due=0,**fields)
    conn.execute("DELETE FROM service_graph_jobs WHERE token=?",(job["token"],))


def recover_jobs(conn):
    for job in conn.execute("SELECT * FROM service_graph_jobs").fetchall():
        restore_failed(conn,job,"service_interrupted")


def finish(nid,token, *, success, reason="graph_timeout", started=None, deadline=None):
    with db.manual_graph_edit():
        with db.connect() as conn:
            job=conn.execute("SELECT * FROM service_graph_jobs WHERE token=? AND node_id=?",(token,nid)).fetchone()
            if job:
                if success and job["applied"] and (deadline is None or time.monotonic()<deadline):
                    db.update_node(nid,connection=conn,graph_work_due=0)
                    undo=json.loads(job["undo"])
                    if "baseline_cache" in undo:
                        from .baseline_service import acknowledge
                        acknowledge(conn, nid, undo["baseline_cache"], started)
                    elif started is not None:
                        db.update_node(nid,connection=conn,judge_ms=round((time.monotonic()-started)*1000,1))
                    conn.execute("DELETE FROM service_graph_jobs WHERE token=?",(token,))
                    if deadline is not None and time.monotonic() >= deadline:
                        raise TimeoutError("service_ack_deadline")
                else:
                    restore_failed(conn,job,"graph_timeout" if success else reason)
            elif not success:
                # Timeout during bootstrap, before acquiring a job. Never release another owner's work.
                other=conn.execute("SELECT 1 FROM service_graph_jobs WHERE node_id=?",(nid,)).fetchone()
                if not other:
                    db.update_node(nid,connection=conn,graph_work_due=0)
                if not other and not db.finish_locked_analysis(nid,connection=conn):
                    conn.execute("""UPDATE nodes SET state='done',graph_status=COALESCE(graph_status,'error'),
                        error=? WHERE id=? AND state='analyzing'""",("관계 분석이 중단됐어요.",nid))

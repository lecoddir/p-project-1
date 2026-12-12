"""The service boundary for the preserved Baseline Judge. Its worker has no API credentials."""
import asyncio
import base64
import json
from pathlib import Path
import threading
import time

from evaluation.process_guard import GuardedProcess
from . import config, db, judge, service_store


def environment():
    from .service_graph import worker_env
    env = worker_env()
    # The service may have obtained these values from its private .env. Only
    # resolved, non-secret local model settings are passed to the compute Job.
    for key in ("JUDGE_MODE", "JUDGE_EMBED_REPO", "JUDGE_EMBED_FILE", "JUDGE_TEXT_PREFIX",
                "JUDGE_POOLING", "JUDGE_MAX_TOKENS", "JUDGE_THREADS", "JUDGE_ACCEPT", "JUDGE_WEIGHTS"):
        env[key] = str(getattr(config, key))
    env["JUDGE_LOCAL_ONLY"] = "true"
    return env


def probe_serve(channel, _payload):
    channel.recv()
    model = judge.Judge()
    channel.send({"load_ms": round(model.embedder.load_ms)})


class Readiness:
    """Readiness checks never load ONNX into the web server process."""
    def __init__(self):
        self.ready = threading.Event()
        self.load_ms = None
        self.error = None

    def start(self):
        if config.JUDGE_MODE != "model":
            self.ready.set()
            return
        self.ready.clear()
        self.load_ms = self.error = None
        threading.Thread(target=self._probe, name="baseline-readiness", daemon=True).start()

    def _probe(self):
        from .service_graph import TURN_SECONDS
        deadline = time.monotonic() + TURN_SECONDS
        worker = GuardedProcess(target="app.baseline_service:probe_serve", env=environment(),
                                cwd=config.BACKEND_DIR, deadline=deadline)
        try:
            worker.start(timeout=min(5, TURN_SECONDS))
            result = asyncio.run(worker.request({}, timeout=max(.001, deadline-time.monotonic())))
            self.load_ms = result["load_ms"]
        except Exception:
            self.error = "로컬 판단 모델 준비에 실패했습니다."
        finally:
            try:
                worker.close()
            finally:
                self.ready.set()


def begin(node_id, token):
    with db.manual_graph_edit(), db.connect() as conn:
        node = db.get_node(node_id, with_emb=True)
        if not node or not node["answer"]:
            raise ValueError("missing_complete_answer")
        if service_store.locked(conn, node_id):
            db.finish_locked_analysis(node_id, connection=conn)
            conn.execute("""UPDATE nodes SET graph_work_due=0 WHERE id=? AND NOT EXISTS
                (SELECT 1 FROM service_graph_jobs WHERE node_id=?)""", (node_id,node_id))
            return False
        if conn.execute("SELECT 1 FROM service_graph_jobs WHERE session_id=?", (node["session_id"],)).fetchone():
            raise db.SessionBusy("이미 분석 중인 문답이 있어요.")
        fields = {k:node[k] for k in ("graph_status","error","judge_ms","judge_detail","title","summary","pos_x","pos_y")}
        undo = {"edges": db.edges_for_target(node_id), "record": None, "fields": fields}
        conn.execute("INSERT INTO service_graph_jobs(session_id,node_id,token,undo) VALUES(?,?,?,?)",
                     (node["session_id"], node_id, token, json.dumps(undo,ensure_ascii=False)))
        db.update_node(node_id,connection=conn,graph_work_due=1,state="analyzing")
        return True


def controller_serve(channel, _payload):
    from . import main
    msg = channel.recv()
    config.DB_PATH = Path(msg["database"])
    nid, token = msg["nid"], msg["token"]
    try:
        if not begin(nid, token):
            channel.send({"kind":"locked"})
            return
        model = judge.Judge() if config.JUDGE_MODE == "model" else None
        main.analyze_local(nid, local_judge=model, preliminary_answer=msg.get("preliminary_answer"),
                           job=(token,msg["deadline"]))
        result = "applied"
    except db.SessionBusy:
        result = "busy"
    except Exception:
        result = "failed"
    channel.send({"kind": result})


def stage(node, decision, valid, fields, token, deadline, started, used_prefix):
    """Provisional graph and durable undo are one SQLite commit. Cache writes wait for acknowledgement."""
    from .main import store_auto_graph
    nid, sid = node["id"], node["session_id"]
    with db.manual_graph_edit(), db.connect() as conn:
        job = conn.execute("SELECT undo FROM service_graph_jobs WHERE token=? AND node_id=?", (token,nid)).fetchone()
        if not job or time.monotonic() >= deadline:
            raise TimeoutError("obsolete_baseline_write")
        if not store_auto_graph(sid,nid,decision,valid,fields,node):
            return
        detail = fields["judge_detail"]
        graph = detail["graph_engine"]
        graph["engine_timing"] = graph.get("timing")
        graph["timing"] = {"graph_seconds":time.perf_counter()-started, "scope":"through_provisional_graph",
                           "preliminary_decision_during_answer":False, "used_original_answer_prefix":used_prefix}
        db.update_node(nid,connection=conn,judge_detail=detail)
        db.touch_session(sid)
        undo = json.loads(job["undo"])
        stored = db.get_node(nid)
        undo["written"] = {k:fields[k] for k in ("title","summary","pos_x","pos_y")
                           if stored[k]==fields[k] and node[k]==undo["fields"][k]}
        cache = dict(decision.updated)
        if decision.q_emb is not None:
            cache[nid] = (decision.q_emb, decision.a_emb)
        undo["baseline_cache"] = [[cid,base64.b64encode(judge.to_blob(q)).decode("ascii"),
                                   base64.b64encode(judge.to_blob(a)).decode("ascii"),decision.emb_model]
                                  for cid,(q,a) in cache.items()]
        conn.execute("UPDATE service_graph_jobs SET applied=1,undo=? WHERE token=?", (json.dumps(undo),token))
        if time.monotonic() >= deadline:
            raise TimeoutError("baseline_save_deadline")


def acknowledge(conn, nid, cache, started):
    if service_store.locked(conn,nid):
        return
    for cid,q,a,model in cache:
        db.update_node(cid,connection=conn,q_emb=base64.b64decode(q),a_emb=base64.b64decode(a),emb_model=model)
    detail = db.get_node(nid)["judge_detail"]
    timing = detail["graph_engine"]["timing"]
    timing.update(graph_seconds=time.monotonic()-started, scope="fixed_qa_through_committed_graph")
    db.update_node(nid,connection=conn,judge_detail=detail)

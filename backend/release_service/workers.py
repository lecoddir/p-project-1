"""Use the frozen controller/worker and their original process trees and deadlines."""
import os

from .policy import ENGINE, checkpoint, loopback_only, require, verify_bytes


class CheckedMessage:
    def __init__(self, channel, message):
        self.channel = channel
        self.message = message

    def recv(self):
        require(self.message is not None, "duplicate_worker_request")
        msg, self.message = self.message, None
        return msg

    def __getattr__(self, name):
        return getattr(self.channel, name)


def controller(channel, payload):
    from app import service_graph
    from .storage import data_path
    from pathlib import Path
    import sys
    msg = channel.recv()
    path = Path(msg["database"])
    require(path.name == "app.db" and path.parent == data_path(path.parent), "foreign_worker_db")
    mode = os.environ.get("LINKTOMAP_SERVICE_TRANSPORT")
    require(msg["mode"] == mode and mode in ("fake","openai") and msg["request_seconds"] == 30,
            "worker_transport_mismatch")
    if mode == "fake":
        from .offline import recorded_relations
        service_graph.ServiceResponses = recorded_relations(path.parent)
        sys.addaudithook(loopback_only)
        require(not os.environ.get("OPENAI_API_KEY") and not os.environ.get("ANSWER_API_KEY"), "fake_credentials")
    from . import budget, transport
    job=os.environ.get("LTM_APPROVED_JOB")
    with budget.transaction(path) as c:
        matched=c.execute("""UPDATE cost_jobs SET graph_token=? WHERE id=? AND nid=? AND status='active'
              AND EXISTS(SELECT 1 FROM nodes n JOIN sessions s ON s.id=n.session_id
              WHERE n.id=cost_jobs.nid AND s.id=cost_jobs.sid AND s.user_id=cost_jobs.owner)""",
              (msg["token"],job,msg["nid"]))
        require(matched.rowcount==1,"unowned_worker")
    service_graph.ServiceResponses=transport.metered(service_graph.ServiceResponses,path,job,msg["nid"])
    service_graph.COMPUTE = "release_service.workers:compute"
    service_graph.controller_serve(CheckedMessage(channel, msg), payload)


def compute(channel, payload):
    from app import config, service_graph
    from app.graph_engines.proposed.state import ENGINE_VERSION
    require(config.GRAPH_ENGINE == ENGINE and ENGINE_VERSION == "2.1.0", "worker_version_mismatch")
    verify_bytes()
    msg = channel.recv()
    ctx = msg["context"]
    sid = ctx["request"]["session_id"]
    require(ctx["engine"] == ENGINE and ctx["run_id"] == f"service/{sid}/{ENGINE}"
            and "without" not in ctx, "worker_engine_mismatch")
    checkpoint(ctx["previous"], sid)
    service_graph.compute_serve(CheckedMessage(channel, msg), payload)

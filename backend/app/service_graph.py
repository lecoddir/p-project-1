"""Guarded service adapter. Only the coordinator owns the provider and SQLite writes."""
import asyncio
import json
import os
from pathlib import Path
import tempfile
import time
import uuid

from evaluation.process_guard import GuardError, GuardedProcess, GuardTimeout, clean_environment
from . import config, db, service_store as store
from .providers.openai_client import ProviderError
from .providers.service_responses import ServiceResponses

BASELINE_CONTROLLER = "app.baseline_service:controller_serve"
CONTROLLER = "app.service_graph:controller_serve"
COMPUTE = "app.service_graph:compute_serve"
TURN_SECONDS = 120.
REQUEST_SECONDS = 30.


def worker_env(*, provider=False):
    env=clean_environment()
    env.update(LINKTOMAP_MODE="evaluation",DATA_DIR=str(Path(tempfile.gettempdir())/"linktomap-compute"),
               MODELS_DIR=str(config.MODELS_DIR),HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false",PYTHONDONTWRITEBYTECODE="1")
    if provider:
        keys = ["OPENAI_API_KEY", "LINKTOMAP_SMOKE_LEDGER"]
        if config.ANSWER_PROVIDER == "openai":
            keys.extend(("ANSWER_API_KEY","ANSWER_BASE_URL","ANSWER_EXTRA_BODY"))
        env["ANSWER_MODEL"] = config.ANSWER_MODEL
        for k in keys:
            if k in os.environ: env[k]=os.environ[k]
    return env


def restore_service(engine, req, ctx):
    from .graph_engines.proposed.state import add_conditions, checkpoint, graph_rows, identity
    from .graph_engines.proposed.retrieval import digest
    if not req.prefix: return None,"empty"
    rows=graph_rows(req,engine.engine_id)
    key=identity(ctx["run_id"],req,engine.engine_id,engine.without,engine.search.backend.identity if engine.search else None)
    ledger=[]
    for turn,events in zip(req.prefix,ctx["events"],strict=True):
        ledger=add_conditions(ledger,events,turn)
    state=checkpoint(key,req.prefix,rows,engine.search.snapshot(req.prefix) if engine.search else None,ledger)
    saved=ctx["previous"]
    if saved:
        if saved.get("sha256")!=digest({k:v for k,v in saved.items() if k!="sha256"}):
            raise ValueError("corrupt_or_foreign_service_checkpoint")
        if saved.get("engine_version")=="2.0.0":
            prior_key={**key,"engine_version":"2.0.0"}
            if all(saved.get(k)==v for k,v in prior_key.items()):
                return state,"rebuilt_v21_from_committed_events_and_edges"
        if saved.get("engine_version")=="1.1.0":
            legacy=identity(ctx["run_id"],req,engine.engine_id,engine.without,
                            engine.search.backend.identity if engine.search else None,legacy=True)
            if all(saved.get(k)==v for k,v in legacy.items()):
                return state,"rebuilt_v21_from_committed_events_and_edges"
        if any(saved.get(k)!=v for k,v in key.items()):
            raise ValueError("corrupt_or_foreign_service_checkpoint")
        if saved==state: return saved,"checkpoint"
    return state,"rebuilt_from_committed_events_and_edges"


def compute_serve(channel,_payload):
    from evaluation.runner import no_network
    from .graph_engines.registry import create_engine
    from .graph_engines.proposed.engine import TransientTransport
    from .graph_engines.proposed.state import validate_transition
    msg=channel.recv();ctx=msg["context"];req=store.request_from(ctx["request"])
    async def relay(stage,body,limit):
        reply=channel.call({"stage":stage,"body":body,"deadline":min(msg["deadline"],time.monotonic()+limit)})
        if reply["kind"]=="transient":raise TransientTransport()
        if reply["kind"]=="error":
            from .graph_engines.proposed.evidence import Invalid
            raise Invalid(reply["category"], **reply.get("http_diagnostics",{}))
        return reply["value"]
    async def decide():
        engine=create_engine(ctx["engine"],transport=relay)
        reused = sum(engine.search.restore_passage(t,engine.engine_id,ctx["passages"].get(t.turn_id))
                     for t in req.prefix) if engine.search else 0
        previous,how=restore_service(engine,req,ctx)
        result=await engine.decide_service(req,run_id=ctx["run_id"],previous_state=previous,deadline=msg["deadline"])
        validate_transition(result,req,previous,ctx["run_id"])
        result["diagnostics"]["service_restore"]=how
        result["diagnostics"]["restored_passages"]=reused
        if engine.search:
            result["service_passage"]=engine.search.export_passage(req,engine.engine_id)
        return result
    async def offline_decision():
        # Windows creates a local socket pair for its event loop before application code runs.
        with no_network(True):
            return await decide()
    channel.send(asyncio.run(offline_decision()))


async def _coordinate(channel,msg):
    from evaluation.runner import no_network
    from .providers.openai_client import usage_fields
    nid,token,deadline=msg["nid"],msg["token"],msg["deadline"]
    config.DB_PATH=Path(msg["database"])
    try:
        context=store.begin(nid,token)
    except db.SessionBusy:
        return {"kind":"busy"}
    if context is None:return {"kind":"locked"}
    transport=ServiceResponses(msg["mode"])
    compute=GuardedProcess(target=COMPUTE,env=worker_env(),cwd=config.BACKEND_DIR,deadline=deadline)
    attempts=[]
    async def rpc(event):
        if event["stage"] not in ("evidence","verification"):raise ValueError("invalid_service_rpc")
        end=min(event["deadline"],deadline,time.monotonic()+msg["request_seconds"])
        if end<=time.monotonic():raise TimeoutError()
        channel.event({"deadline":end,"stage":event["stage"]})
        record={"stage":event["stage"],"usage":None}
        attempts.append(record)
        try:
            envelope=await transport.request(event["stage"],event["body"],end-time.monotonic())
            record["usage"]=usage_fields(envelope) if envelope.get("usage") is not None else None
            reply={"kind":"response","value":envelope}
        except ProviderError as error:
            record.update(http_status=error.status_code, http_diagnostics=getattr(error,"diagnostics",{}))
            if error.category=="timeout":raise TimeoutError() from None
            reply={"kind":"transient" if error.category in ("rate_limit","network_error","server_error") else "error",
                   "category":error.category, "http_diagnostics":record["http_diagnostics"]}
        if time.monotonic()>=end:raise TimeoutError()
        channel.event({"deadline":deadline,"stage":"decision"})
        return reply
    try:
        with no_network(msg["mode"]!="openai"):
            compute.start(timeout=min(5,max(.001,deadline-time.monotonic())))
            result=await compute.request({"context":context,"deadline":deadline},
                timeout=max(.001,deadline-time.monotonic()),on_event=rpc)
    finally:
        compute.close()
        await transport.close()
    result["usage"]={"provider":msg["mode"],"service_usage":attempts}
    store.apply(nid,token,context,result,deadline,msg["started"])
    return {"kind":"applied"}


def controller_serve(channel,_payload):
    msg=channel.recv()
    try: result=asyncio.run(_coordinate(channel,msg))
    except (TimeoutError,GuardTimeout): result={"kind":"timeout"}
    except Exception: result={"kind":"failed"}
    channel.send(result)


def finish_serve(channel,_payload):
    msg=channel.recv();config.DB_PATH=Path(msg["database"])
    store.finish(msg["nid"],msg["token"],success=msg["success"],reason=msg["reason"],
                 started=msg.get("started"),deadline=msg.get("deadline"))
    channel.send({"finished":True})


def transport_mode():
    mode=config.SERVICE_RELATION_TRANSPORT
    if mode=="openai" and config.APP_MODE!="service":
        return "disabled"
    return mode


async def run(nid, *, deadline=None, baseline=False, preliminary_answer=None):
    started=time.monotonic()
    deadline=min(deadline, started+TURN_SECONDS) if deadline is not None else started+TURN_SECONDS
    token=uuid.uuid4().hex
    mode=transport_mode()
    from . import baseline_service
    target = BASELINE_CONTROLLER if baseline else CONTROLLER
    env = baseline_service.environment() if baseline else worker_env(provider=mode=="openai")
    worker=GuardedProcess(target=target,env=env,cwd=config.BACKEND_DIR,deadline=deadline)
    common={"database":str(config.DB_PATH),"nid":nid,"token":token,"started":started,"deadline":deadline}
    def phase(event):
        worker.set_phase_deadline(min(deadline,event["deadline"]))
    outcome="failed"
    try:
        worker.start(timeout=min(5,TURN_SECONDS))
        message=dict(common,mode=mode,request_seconds=REQUEST_SECONDS)
        if baseline:
            message["preliminary_answer"] = preliminary_answer
        reply=await worker.request(message,
                                   timeout=max(.001,deadline-time.monotonic()),on_event=phase)
        outcome=reply["kind"]
    except (GuardTimeout,TimeoutError):
        outcome="timeout"
    except GuardError:
        outcome="failed"
    finally:
        cleanup=worker.close()
        if not cleanup["tree_terminated"]:raise RuntimeError("service_tree_cleanup_unverified")
        if outcome not in ("busy","locked"):
            # Undo unacknowledged commit only after the entire prior Job has exited.
            finish_deadline=(deadline if outcome=="applied" else time.monotonic()+8)
            final=GuardedProcess(target="app.service_graph:finish_serve",env=worker_env(),cwd=config.BACKEND_DIR,deadline=finish_deadline)
            try:
                final.start(timeout=min(4,max(.001,finish_deadline-time.monotonic())))
                await final.request(dict(common,success=outcome=="applied",reason="graph_"+outcome),
                                    timeout=max(.001,finish_deadline-time.monotonic()))
            except (GuardTimeout, GuardError):
                # A durably acknowledged commit wins. Otherwise resolve its durable undo record.
                final.close()
                recovery=GuardedProcess(target="app.service_graph:finish_serve",env=worker_env(),
                                        cwd=config.BACKEND_DIR,deadline=time.monotonic()+8)
                try:
                    recovery.start()
                    await recovery.request(dict(common,success=False,reason="graph_timeout"),timeout=7)
                finally:recovery.close()
            finally:final.close()
    if outcome=="busy":raise db.SessionBusy("이미 관계를 분석하고 있어요.")
    return {"node":db.get_node(nid),"edges":db.edges_for_target(nid)}


def answer_serve(channel,_payload):
    msg=channel.recv()
    async def invoke():
        provider=ServiceResponses("openai")
        try:return await provider.answer(msg["messages"],msg["system"],baseline=msg["baseline"])
        finally:await provider.close()
    try:channel.send({"value":asyncio.run(invoke())})
    except ProviderError as exc:channel.send({"error":exc.category})


async def official_answer(messages,system,*,baseline=False):
    if transport_mode()!="openai":raise ProviderError("service_transport_disabled")
    deadline=time.monotonic()+REQUEST_SECONDS
    guarded=GuardedProcess(target="app.service_graph:answer_serve",env=worker_env(provider=True),cwd=config.BACKEND_DIR,deadline=deadline)
    try:
        guarded.start()
        reply=await guarded.request({"messages":messages,"system":system,"baseline":baseline},timeout=max(.001,deadline-time.monotonic()))
        if "error" in reply:raise ProviderError(reply["error"])
        return reply["value"]
    finally:guarded.close()

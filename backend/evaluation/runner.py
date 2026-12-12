"""Sequential input-only replay. Seals predictions before any scorer is loaded."""
from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Mapping, MutableMapping
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
import asyncio
import copy
import functools
import hashlib
import inspect
import json
import os
import socket
import sys
import time
import uuid
from dataclasses import asdict

from .dataset_loader import load_inputs, require, sha, json_bytes

_LIVE_REPLAY_TOKEN = object()


def freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({k:freeze(v) for k,v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze(v) for v in value)
    return value


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as f:
        f.write(json_bytes(data))
        f.flush()
        os.fsync(f.fileno())
    # OneDrive/antivirus may briefly share-lock a newly flushed file on Windows.
    # Retry only this atomic rename; never replay inference or append again.
    for attempt in range(4):
        try:
            temp.replace(path)
            return
        except PermissionError as exc:
            if getattr(exc,"winerror",None) not in (5,32,33) or attempt==3:raise
            time.sleep(.025*(attempt+1))


def read_lines(path):
    raw = path.read_bytes()
    require(not raw or raw.endswith(b"\n") and b"\r" not in raw, "prediction journal is truncated; preserve it for diagnosis")
    return [json.loads(line) for line in raw[:-1].split(b"\n")] if raw else []


def code_digest():
    root = Path(__file__).resolve().parents[1]
    names = [*sorted((root / "evaluation").glob("*.py")), *sorted((root / "app").rglob("*.py"))]
    return sha(b"".join(p.relative_to(root).as_posix().encode() + b"\0" + p.read_bytes() for p in names))


def effective_configuration(config, *, offline, turn_timeout, run_timeout):
    """Pin effective non-secret settings and all model artifacts actually used."""
    from app import config as settings
    names = ("ANSWER_PROVIDER", "ANSWER_MODEL", "ANSWER_HISTORY_CHARS", "ANSWER_EFFORT",
             "ANSWER_MAX_TOKENS", "OPENAI_REASONING_EFFORT", "OPENAI_MAX_OUTPUT_TOKENS",
             "JUDGE_MODE", "JUDGE_LOCAL_ONLY", "GRAPH_ENGINE", "JUDGE_EMBED_REPO", "JUDGE_EMBED_FILE",
             "JUDGE_TEXT_PREFIX", "JUDGE_POOLING", "JUDGE_MAX_TOKENS", "JUDGE_THREADS", "JUDGE_ACCEPT")
    values = {name:getattr(settings,name) for name in names}
    artifacts = {"judge_weights":Path(settings.JUDGE_WEIGHTS)}
    if not offline or config.get("uses_local_onnx") is True:
        local = settings.MODELS_DIR / settings.JUDGE_EMBED_REPO.replace("/", "__")
        artifacts.update(tokenizer=local/"tokenizer.json", embedding=local/settings.JUDGE_EMBED_FILE)
    pinned = {}
    for name, path in artifacts.items():
        path = path.resolve()
        pinned[name] = {"path":str(path), "sha256":sha(path.read_bytes()) if path.is_file() else None}
    return {"request_config":config, "effective_settings":values, "artifacts":pinned,
            "offline":offline,"turn_timeout_seconds":turn_timeout,"run_timeout_seconds":run_timeout}


def graph_record(record, proposed):
    if proposed or record.get("engine_id") in ("team_inseong_l1", "team_eunpyo_lgbm_e5"):
        return {k: copy.deepcopy(record[k]) for k in
                ("session_id", "turn_id", "engine_id", "status", "parents", "runtime_parents")}
    return copy.deepcopy(record)


def runtime_record(record):
    value = copy.deepcopy(record)
    value["parents"] = list(record.get("runtime_parents", []))
    value.pop("raw_output", None)
    return freeze(value)


def metadata_for(engine, turn_id):
    metadata = getattr(engine,"metadata_by_turn",None)
    value = metadata.get(turn_id,{}) if isinstance(metadata,Mapping) else {}
    return copy.deepcopy(value) if isinstance(value,dict) else {}


@contextmanager
def no_network(enabled):
    if not enabled:
        yield
        return
    original = (socket.socket.connect, socket.socket.connect_ex, socket.create_connection)
    def denied(*_args, **_kwargs):
        raise RuntimeError("offline_network_forbidden")
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = denied
    try:
        yield
    finally:
        socket.socket.connect, socket.socket.connect_ex, socket.create_connection = original


def safe_config(config):
    config = copy.deepcopy(config or {})
    def visit(obj):
        if isinstance(obj, dict):
            for key, value in obj.items():
                require(not any(term in key.lower() for term in ("secret", "api_key", "authorization", "password", "token_value")), "secret-bearing execution config forbidden")
                visit(value)
        elif isinstance(obj, list):
            for value in obj:
                visit(value)
    visit(config)
    json_bytes(config)
    return config


def factory_spec(factory,engine_id,offline,options):
    """Trusted importable callable/partial plus JSON values, never closure pickling."""
    args=[];kwargs={}
    if isinstance(factory,dict):
        require(set(factory)=={"target","args","kwargs"},"invalid worker factory specification")
        json.dumps(factory,allow_nan=False)
        return copy.deepcopy(factory)
    if factory is None:
        target="app.graph_engines.registry:create_engine"
        args=[engine_id];kwargs={"offline":offline}
    else:
        if isinstance(factory,functools.partial):
            args=list(factory.args);kwargs=dict(factory.keywords or {});factory=factory.func
        if isinstance(factory,str):target=factory
        else:
            module=getattr(factory,"__module__","");name=getattr(factory,"__qualname__","")
            require(module and module!="__main__" and name and "<" not in name,
                    "worker factory must be importable; use module:qualname and JSON engine_options")
            target=module+":"+name
        require(":" in target and "<" not in target,"importable worker factory required")
    kwargs.update(options or {})
    spec={"target":target,"args":args,"kwargs":kwargs}
    json.dumps(spec,allow_nan=False)
    return spec


def worker_environment():
    env=dict(os.environ)
    for key in ("OPENAI_API_KEY","ANSWER_API_KEY","ANTHROPIC_API_KEY","ANTHROPIC_AUTH_TOKEN","ANTHROPIC_PROFILE","GROQ_API_KEY"):
        env.pop(key,None)
    return env


def rollback_pending_append(output_dir,reason,*,expected_owner=None,expected_run_id=None,pending_override=None):
    """Revoke only a declared in-flight append after its worker is stopped."""
    out=Path(output_dir);mp=out/"prediction_manifest.json"
    if not mp.exists():return None
    manifest=json.loads(mp.read_bytes());pending=manifest.get("pending_append") or pending_override
    if manifest.get("status")=="complete" and manifest.get("active_owner_nonce")!=expected_owner:return manifest
    require(isinstance(expected_owner,str) and manifest.get("active_owner_nonce")==expected_owner,
            "recovery ownership mismatch; no mutation permitted")
    if expected_run_id is not None:require(manifest.get("run_id")==expected_run_id,"recovery run identity mismatch")
    interruption={"error_category":reason.get("category") if isinstance(reason,dict) else reason,
                  "timing_coverage":"partial_supervisor_termination"}
    if isinstance(reason,dict):
        interruption.update({key:reason[key] for key in ("phase","run_elapsed_seconds","phase_elapsed_seconds",
            "phase_deadline","observed_at","finished_at","cutoff_monotonic","deadline","observed_monotonic",
            "run_started_at","failure_observed_at","failure_observed_monotonic","phase_started_at",
            "phase_started_monotonic","phase_deadline_monotonic","phase_deadline_seconds") if key in reason})
        if "run_elapsed_seconds" not in reason and "elapsed_seconds" in reason:
            interruption["run_elapsed_seconds"]=reason["elapsed_seconds"]
        if "phase_elapsed_seconds" in reason:interruption["elapsed_seconds"]=reason["phase_elapsed_seconds"]
    if not pending:
        for name,key in (("predictions.jsonl","predictions"),("timings.jsonl","timings")):
            require(sha((out/name).read_bytes())==manifest[key+"_sha256"],"unregistered journal change; no repair permitted")
        manifest.update(status="interrupted",sealed=True,finished_at=utcnow())
        manifest.setdefault("interruption",interruption)
        write_json(mp,manifest)
        return manifest
    quarantined=[]
    for name,key in (("predictions.jsonl","predictions"),("timings.jsonl","timings")):
        path=out/name;raw=path.read_bytes();size=pending[key+"_bytes"]
        require(len(raw)>=size and sha(raw[:size])==pending[key+"_sha256"],"pending append prefix mismatch; no repair permitted")
        if raw[size:]:
            quarantined.append({"journal":name,"discarded_bytes":len(raw)-size,"discarded_sha256":sha(raw[size:])})
        with path.open("r+b") as f:
            f.truncate(size);f.flush();os.fsync(f.fileno())
    manifest.pop("pending_append",None)
    manifest.setdefault("rejected_appends",[]).append({"session_id":pending["session_id"],"turn_id":pending["turn_id"],
        "reason":reason,"files":quarantined})
    previous_count=pending.get("completed_turns",manifest["completed_turns"])
    manifest.update(status="interrupted",sealed=True,predictions_sha256=pending["predictions_sha256"],
                    timings_sha256=pending["timings_sha256"],acknowledged_turns=previous_count,completed_turns=previous_count,
                    record_order=pending.get("record_order",manifest.get("record_order",[])[:previous_count]))
    manifest.setdefault("interruption",interruption)
    manifest["finished_at"]=utcnow()
    write_json(mp,manifest)
    return manifest


async def run_replay(input_dir: Path,output_dir: Path, *, engine_id="baseline_openai_replay",engine_factory=None,
                     session_ids=None,offline=True,mode="offline",config=None,resume=False,
                     turn_timeout=None,run_timeout=None,live_token=None,init_timeout=120.0,
                     engine_options=None,metadata_provider=None):
    """Outer killable supervisor includes controller validation and result I/O."""
    from app.graph_engines.proposed import ENGINE_IDS
    proposed = engine_id in ENGINE_IDS
    if mode == "team-synthetic":
        from .team_engine import VERSIONS
        require(engine_id in VERSIONS and offline and metadata_provider is None and engine_factory is not None,
                "pinned offline team replay required")
        if os.environ.get("LINKTOMAP_MODE") != "test":
            require(isinstance(engine_factory,dict) and engine_factory.get("target")=="evaluation.team_engine:create_team_engine"
                    and engine_factory.get("args",[])[:1]==[engine_id] and not engine_factory.get("kwargs")
                    and not engine_options, "team evaluation requires the isolated native factory")
    if proposed or mode == "development":
        require(proposed and mode == "development" and offline and run_timeout is not None and
                engine_factory is None and metadata_provider is None, "pinned offline development replay required")
        require(set(engine_options or {}) <= {"without"}, "unsupported proposed engine option")
        require(not config, "proposed input accepts only the engine and its single ablation")
        config = dict(config or {}, uses_local_onnx=engine_id != "ecp_v1" and (engine_options or {}).get("without") != "dense")
    turn_timeout = (120.0 if proposed or mode == "team-synthetic" else 30.0) if turn_timeout is None else turn_timeout
    run_timeout = 900.0 if run_timeout is None else run_timeout
    require(mode in ("offline", "development", "team-synthetic") and offline or mode=="live" and not offline and live_token is _LIVE_REPLAY_TOKEN,
            "live replay is available only through bounded smoke-live")
    spec=factory_spec(engine_factory,engine_id,offline,engine_options)
    from .replay_controller import guarded_replay
    payload={"input_dir":str(Path(input_dir).resolve()),"output_dir":str(Path(output_dir).resolve()),
        "engine_id":engine_id,"engine_factory":spec,"session_ids":session_ids,"offline":offline,"mode":mode,
        "config":safe_config(config),"resume":resume,"turn_timeout":turn_timeout,"run_timeout":run_timeout,"init_timeout":init_timeout}
    return await guarded_replay(payload,metadata_provider=metadata_provider)


async def _run_replay(input_dir: Path, output_dir: Path, *, engine_id="baseline_openai_replay", engine_factory=None,
                     session_ids=None, offline=True, mode="offline", config=None, resume=False,
                     turn_timeout=30.0, run_timeout=900.0, live_token=None, init_timeout=120.0,
                     engine_options=None, metadata_provider=None, supervisor_event=None,supervisor_owner=None,
                     window_turns=None, operation_ticket=None, operation_rpc=None):
    started = time.perf_counter()
    start_wall = utcnow()
    async def emit(name,**values):
        if supervisor_event is not None:
            result=supervisor_event({"kind":name,**values})
            if inspect.isawaitable(result):await result
    require(0<turn_timeout<=120 and 0<init_timeout<=120 and 0<run_timeout<=900,"bounded positive replay deadlines required")
    deadline=time.monotonic()+run_timeout
    owner_nonce=supervisor_owner or uuid.uuid4().hex
    live_dev = mode in ("5a","5b")
    authorized = mode == "operator-window"
    campaign = mode == "campaign-synthetic" or authorized
    if authorized:
        from evaluation_control.authority import authorized_input
        require(operation_rpc is not None and operation_ticket is not None,"operator window requires authorized supervisor")
        data=authorized_input(operation_ticket,Path(input_dir),Path(output_dir),session_ids,engine_id,engine_factory,config,window_turns,offline)
    elif campaign:
        from .campaign_spec import validate_window
        validate_window(engine_id, engine_factory, config, session_ids, window_turns, offline)
    else:
        require(window_turns is None, "windowing is campaign-only")
    proposed = (mode == "development" or live_dev and engine_id != "baseline_openai_replay"
                or campaign and engine_id in ("ecp_v1","mhrp_v1","gasp_v1"))
    team = mode == "team-synthetic" or campaign and engine_id.startswith("team_")
    require(authorized or mode in ("offline", "development", "team-synthetic", "campaign-synthetic") and offline or (mode == "live" or live_dev) and not offline and live_token is _LIVE_REPLAY_TOKEN,
            "live replay is available only through bounded smoke-live")
    # Boundary validation precedes engine import/construction and every API opportunity.
    if not authorized:
        data = load_inputs(Path(input_dir), session_ids=session_ids, mode=mode)
    config = safe_config(config)
    # Explicit evaluation mode prevents app.config's normal dotenv path.
    require(os.environ.get("LINKTOMAP_MODE") in ("evaluation", "test"), "explicit evaluation/test configuration required")
    require(bool(os.environ.get("DATA_DIR")), "isolated DATA_DIR required")
    product_data = Path(__file__).resolve().parents[1] / "data"
    require(not Path(os.environ["DATA_DIR"]).resolve().is_relative_to(product_data.resolve()), "product DATA_DIR forbidden")
    from app.graph_engines.interface import EngineRequest, Turn
    from app.graph_engines.validation import validate_result
    effective = effective_configuration(config,offline=offline,turn_timeout=turn_timeout,run_timeout=run_timeout)
    if authorized:
        profile=config["profile"]
        require(effective["effective_settings"]==profile["effective"] and all(item["sha256"]==profile["assets"].get(k)
            for k,item in effective["artifacts"].items()),"approved model settings or local asset mismatch")
    spec=factory_spec(engine_factory,engine_id,offline,engine_options)
    effective.update(init_timeout_seconds=init_timeout,engine_factory=spec,parent_metadata=metadata_provider is not None)
    from .process_guard import GuardedProcess, GuardTimeout
    out = Path(output_dir).resolve()
    require(not out.is_relative_to(Path(input_dir).resolve().parent), "outputs must be outside fixture")
    require(not out.is_relative_to(product_data.resolve()),"product data output directory forbidden")
    out.mkdir(parents=True, exist_ok=True)
    pp, tp, mp = out/"predictions.jsonl", out/"timings.jsonl", out/"prediction_manifest.json"
    identity = {"engine_id":engine_id, "fixture_manifest_sha256":data.manifest_sha256,
                "dataset_version":data.version, "mode":mode, "config_sha256":sha(json_bytes(effective)),
                "effective_configuration":effective,
                "code_sha256":code_digest(), "sessions":[{"session_id":s.session_id,"turn_ids":[t.turn_id for t in s.turns],"input_sha256":s.input_sha256} for s in data.sessions]}
    if resume:
        manifest = json.loads(mp.read_bytes())
        require(manifest["identity"] == identity, "resume identity/config/code/input mismatch")
        require(sha(pp.read_bytes()) == manifest["predictions_sha256"] and sha(tp.read_bytes()) == manifest["timings_sha256"], "resume journal hash mismatch; no automatic truncation or retry")
        saved, timings = read_lines(pp), read_lines(tp)
        require(len(saved) == len(timings) == manifest["completed_turns"], "resume checkpoint mismatch")
        if manifest.get("status") == "complete":
            return manifest
    else:
        require(not any(p.exists() for p in (pp,tp,mp)), "run output exists; use verified resume or a new output directory")
        pp.write_bytes(b"")
        tp.write_bytes(b"")
        saved, timings = [], []
        manifest = {"schema_version":"linktomap.prediction-run.v1", "run_id":str(uuid.uuid4()), "identity":identity,
                    "active_owner_nonce":owner_nonce,
                    "started_at":utcnow(), "status":"running", "sealed":False, "completed_turns":0,
                    "predictions_sha256":sha(b""),"timings_sha256":sha(b""), "segments":[], "initialization_seconds":[],
                    "initialization_records":[], "expected_initializations":0,"expected_segments":0}
        write_json(mp,manifest)
    expected = [(s.session_id,t.turn_id) for s in data.sessions for t in s.turns]
    require([(r["session_id"],r["turn_id"]) for r in saved] == expected[:len(saved)], "resume must be an exact ordered prefix")
    status = "complete"
    worker=None
    relayed_attempts=[]
    active_operation={"phase":"setup","started_at":start_wall,"started_monotonic":time.monotonic()}
    async def on_event(event):
        if authorized:
            require(not team and event.get("event") in ("metadata","evidence","verification"),"unexpected remote request")
            limit=min(turn_deadline,time.monotonic()+30,event.get("deadline",turn_deadline))
            await emit("request_started",deadline=limit,session_id=session.session_id,turn_id=turn.turn_id,stage=event["event"])
            try:return await operation_rpc({"event":"provider","turn":turn.turn_id,"payload":event,"deadline":limit})
            finally:await emit("request_returned",deadline=turn_deadline,**active_operation)
        if live_dev:
            from .development_live import relay
            return await relay(mode,engine_id,session.session_id,turn.turn_id,event,emit,turn_deadline,active_operation)
        if proposed and event.get("event") in ("evidence", "verification"):
            from .development_replay import fake_response
            start = time.monotonic()
            limit = min(turn_deadline, start+30, event["deadline"])
            if limit <= start:
                raise TimeoutError("request_deadline")
            await emit("request_started", deadline=limit, started_monotonic=start, started_at=utcnow(),
                       stage=event["event"], session_id=session.session_id, turn_id=turn.turn_id,
                       usage=None, dispatch="offline_fake")
            from app.graph_engines.proposed.engine import TransientTransport
            try:
                value = {"kind":"response", "value":fake_response(event["event"], event["body"])}
            except TransientTransport:
                value = {"kind":"transient"}
            if time.monotonic() >= limit:
                raise TimeoutError("request_deadline")
            await emit("request_returned", deadline=turn_deadline, **active_operation)
            return value
        require(event.get("event")=="metadata" and metadata_provider is not None,"unexpected worker event")
        owner=getattr(metadata_provider,"__self__",None)
        attempts=getattr(owner,"attempts",None)
        attempt_start=len(attempts) if isinstance(attempts,list) else None
        try:
            value=metadata_provider(*event.get("args",[]),**event.get("kwargs",{}))
            value=await value if inspect.isawaitable(value) else value
        finally:
            if attempt_start is not None:relayed_attempts.extend(copy.deepcopy(attempts[attempt_start:]))
        if attempt_start is None and isinstance(value,dict) and isinstance(value.get("usage"),dict):
            relayed_attempts.extend(value["usage"].get("attempts",[]))
        return value
    def remaining(limit):
        value=min(limit,deadline-time.monotonic())
        if value<=0:raise TimeoutError("run_deadline")
        return value
    manifest["expected_initializations"] = manifest.get("expected_initializations",0) + len(data.sessions)
    manifest["expected_segments"] = manifest.get("expected_segments",0) + 1
    manifest.update(status="running",sealed=False,active_owner_nonce=owner_nonce)
    write_json(mp,manifest)
    await emit("checkpoint",manifest=manifest)
    try:
        with no_network(offline), pp.open("ab") as pf, tp.open("ab") as tf:
            done = 0
            initial_count = len(saved)
            for session in data.sessions:
                if worker is not None:
                    cleanup=worker.close(timeout=10)
                    manifest.setdefault("worker_cleanup",[]).append(cleanup)
                    require(cleanup.get("tree_terminated") is True,"worker tree cleanup unverified")
                    worker=None
                init_start = time.perf_counter()
                init_wall = utcnow()
                active_operation={"phase":"initialization","session_id":session.session_id,"started_at":init_wall,"started_monotonic":time.monotonic()}
                try:
                    init_deadline=min(deadline,time.monotonic()+init_timeout)
                    await emit("init_started",deadline=init_deadline,session_id=session.session_id,
                        started_monotonic=active_operation["started_monotonic"],started_at=init_wall)
                    target="evaluation.replay_worker:serve"
                    boot={"offline":True}
                    if team and sys.platform=="linux":
                        target="evaluation.team_engine:supervised_worker"
                        boot["owner_pid"]=os.getpid()
                    restricted=authorized and not team
                    if restricted:target="evaluation_control.roles:guarded_compute"
                    worker=GuardedProcess(target=target,bootstrap_payload=boot,windows_role="inference" if restricted else None,
                        env=worker_environment(),cwd=Path(__file__).resolve().parents[1],deadline=deadline)
                    worker.start(timeout=remaining(min(5,init_timeout)))
                    response=await worker.request({"op":"init","factory":spec,"settings":effective["effective_settings"],
                        "weights_path":(str(__import__("evaluation_control.roles",fromlist=["runtime"]).runtime()/"backend/app/judge_weights.json")
                            if restricted else effective["artifacts"]["judge_weights"]["path"]),"parent_metadata":metadata_provider is not None or (live_dev or authorized and not team) and not proposed,
                        "evidence_rpc":proposed},
                        timeout=remaining(max(.001,init_deadline-time.monotonic())),on_event=on_event)
                    if response.get("worker_error"):raise RuntimeError("engine_initialization_"+response["worker_error"])
                    await emit("phase_done")
                finally:
                    init_seconds = time.perf_counter()-init_start
                    manifest["initialization_seconds"].append(init_seconds)
                    manifest.setdefault("initialization_records",[]).append({"session_id":session.session_id,
                        "started_at":init_wall,"finished_at":utcnow(),"seconds":init_seconds})
                prefix, graph = [], []
                previous_state = None
                restore_rows=[{"turn_id":r["turn_id"],"metadata":r.get("metadata",{})} for r in saved if r["session_id"]==session.session_id]
                if restore_rows:
                    if team:
                        # The last committed row holds the complete, model-private checkpoint.
                        restore_rows=restore_rows[-1:]
                    await worker.request({"op":"restore","metadata":restore_rows},timeout=remaining(turn_timeout))
                for turn in session.turns:
                    restoring = done < len(saved)
                    if restoring:
                        record = saved[done]
                    else:
                        allowed=remaining(turn_timeout)
                        request = EngineRequest(session_id=session.session_id,turn_id=turn.turn_id,
                            question=turn.question,answer=turn.answer,prefix=tuple(prefix),
                            previous_graph=tuple(runtime_record(r) for r in graph),config=freeze(config))
                        before = time.perf_counter()  # immediately before handing current fixed Q/A to engine
                        before_wall = utcnow()
                        active_operation={"phase":"prediction","session_id":session.session_id,"turn_id":turn.turn_id,"started_at":before_wall,"started_monotonic":time.monotonic()}
                        turn_deadline=min(deadline,time.monotonic()+allowed)
                        await emit("turn_started",deadline=turn_deadline,session_id=session.session_id,turn_id=turn.turn_id,
                            started_monotonic=active_operation["started_monotonic"],started_at=before_wall)
                        terminal_timeout=False
                        metadata={};relayed_attempts.clear()
                        try:
                            raw_request={"session_id":request.session_id,"turn_id":request.turn_id,"question":request.question,"answer":request.answer,
                                "prefix":[asdict(t) for t in prefix],"previous_graph":[dict(r,parents=list(r.get("runtime_parents",[]))) for r in graph],"config":config}
                            message = {"op":"predict","request":raw_request}
                            if proposed:
                                message["state_context"] = {"run_id":manifest["run_id"],
                                    "previous_state":previous_state, "deadline":turn_deadline}
                            if campaign:
                                from .campaign_spec import observe_wire
                                observe_wire(manifest, "predict_request", message)
                            response=await worker.request(message,timeout=allowed,on_event=on_event)
                            if campaign:
                                observe_wire(manifest, "predict_response", response)
                            if time.monotonic()>=turn_deadline:raise TimeoutError("turn_deadline")
                            if response.get("cancelled"):raise asyncio.CancelledError()
                            if response.get("worker_error"):raise RuntimeError(response["worker_error"])
                            result=response.get("result")
                            metadata=response.get("metadata",{})
                        except Exception as exc:
                            if proposed or team:
                                raise
                            terminal_timeout=isinstance(exc,(TimeoutError,GuardTimeout))
                            result = {"session_id":session.session_id,"turn_id":turn.turn_id,"engine_id":engine_id,
                                "status":"error","parents":[],"review_required":False,
                                "diagnostics":{"error_category":"timeout" if terminal_timeout else type(exc).__name__},
                                "usage":{"attempts":list(relayed_attempts),"unknown_usage":not offline},"timing":{}}
                            if hasattr(exc,"evidence"):result["diagnostics"]["worker_evidence"]=exc.evidence
                        malformed = not isinstance(result,dict)
                        if malformed:
                            result = {"session_id":session.session_id,"turn_id":turn.turn_id,"engine_id":engine_id,
                                "status":"error","parents":[],"review_required":False,"diagnostics":{"parse_error":True},
                                "usage":{"unknown_usage":True},"timing":{},"raw_output":result if isinstance(result,str) else str(type(result).__name__)}
                        record = copy.deepcopy(result)
                        if authorized and not team:
                            record["usage"]=await operation_rpc({"event":"usage","turn":turn.turn_id})
                        if live_dev:
                            from .development_live import turn_usage
                            record["usage"]=turn_usage(mode,engine_id,session.session_id,turn.turn_id)
                        issues = validate_result(result,request)
                        if malformed:
                            issues.append("unparseable_engine_result")
                        if result.get("engine_id") != engine_id:
                            issues.append("engine_id_mismatch")
                        if proposed:
                            from app.graph_engines.proposed.state import validate_transition
                            require(not issues, "invalid proposed result")
                            validate_transition(result, request, previous_state, manifest["run_id"])
                        # Envelope identity is trusted; a wrong raw identity remains diagnosable.
                        if (result.get("session_id"),result.get("turn_id")) != (session.session_id,turn.turn_id):
                            record["raw_identity"] = {k:result.get(k) for k in ("session_id","turn_id")}
                        record.update(session_id=session.session_id,turn_id=turn.turn_id,engine_id=engine_id,run_id=manifest["run_id"])
                        diagnostics = record.get("diagnostics") if isinstance(record.get("diagnostics"),dict) else {}
                        record["diagnostics"] = dict(diagnostics,validation_issues=issues)
                        record["runtime_parents"] = list(result["parents"]) if not issues and result.get("status")=="resolved" else []
                        record["metadata"] = metadata
                        record["engine_timing"] = record.get("timing")
                        record["timing"] = {"ref":session.session_id+"/"+turn.turn_id,"journal":"timings.jsonl"}
                        # State is reflected before result persistence. No repair/G03 of raw parents.
                        graph.append(graph_record(record, proposed))
                        metadata = record.get("metadata",{})
                        prefix.append(Turn(session_id=session.session_id,turn_id=turn.turn_id,question=turn.question,answer=turn.answer,
                                           title=metadata.get("title", ""),summary=metadata.get("summary", "")))
                        manifest["pending_append"]={"session_id":session.session_id,"turn_id":turn.turn_id,
                            "predictions_bytes":pp.stat().st_size,"timings_bytes":tp.stat().st_size,
                            "predictions_sha256":manifest["predictions_sha256"],"timings_sha256":manifest["timings_sha256"],
                            "completed_turns":len(saved),"record_order":[[r["session_id"],r["turn_id"]] for r in saved]}
                        write_json(mp,manifest)
                        await emit("checkpoint",manifest=manifest)
                        if not terminal_timeout and time.monotonic()>=turn_deadline:
                            manifest=rollback_pending_append(out,"deadline_before_append",expected_owner=owner_nonce,expected_run_id=manifest["run_id"])
                            raise TimeoutError("replay_deadline")
                        pf.write(json_bytes(record))
                        pf.flush()
                        os.fsync(pf.fileno())
                        elapsed = time.perf_counter()-before
                        late_persistence=not terminal_timeout and time.monotonic()>=turn_deadline
                        if late_persistence:
                            manifest=rollback_pending_append(out,"deadline_during_prediction_persistence",expected_owner=owner_nonce,expected_run_id=manifest["run_id"])
                            raise TimeoutError("replay_deadline")
                        timing = {"session_id":session.session_id,"turn_id":turn.turn_id,"run_id":manifest["run_id"],
                            "graph_seconds":elapsed,"started_at":before_wall,"finished_at":utcnow(),
                            "scope":"before_engine_input_through_validation_state_prediction_write_flush_fsync",
                            "telemetry_write_excluded":True}
                        tf.write(json_bytes(timing)); tf.flush(); os.fsync(tf.fileno())
                        if not terminal_timeout and time.monotonic()>=min(deadline,turn_deadline):
                            manifest=rollback_pending_append(out,"deadline_before_commit",expected_owner=owner_nonce,expected_run_id=manifest["run_id"])
                            raise TimeoutError("replay_deadline")
                        saved.append(record); timings.append(timing)
                        transaction=manifest.pop("pending_append",None)
                        manifest.update(completed_turns=len(saved),record_order=[[r["session_id"],r["turn_id"]] for r in saved],predictions_sha256=sha(pp.read_bytes()),timings_sha256=sha(tp.read_bytes()),sealed=False,status="running")
                        write_json(mp,manifest)
                        if not terminal_timeout and time.monotonic()>=min(deadline,turn_deadline):
                            manifest=rollback_pending_append(out,"deadline_during_commit",expected_owner=owner_nonce,
                                expected_run_id=manifest["run_id"],pending_override=transaction)
                            del saved[transaction["completed_turns"]:];del timings[transaction["completed_turns"]:]
                            raise TimeoutError("replay_deadline")
                        if terminal_timeout:
                            raise TimeoutError("replay_deadline")
                        if mode == "live" and (record.get("status") == "error" or issues):
                            from app.providers.openai_client import ProviderError
                            raise ProviderError(diagnostics.get("error_category") or "replay_validation_failed")
                        await emit("turn_committed")
                    if restoring:
                        graph.append(graph_record(record, proposed))
                        metadata = record.get("metadata",{})
                        prefix.append(Turn(session_id=session.session_id,turn_id=turn.turn_id,question=turn.question,answer=turn.answer,
                                           title=metadata.get("title", ""),summary=metadata.get("summary", "")))
                    if proposed:
                        previous_state = record["next_state"]
                    done += 1
                    if campaign and done - initial_count >= window_turns and done < len(expected):
                        status = "checkpointed"
                        break
    except BaseException as exc:
        status = "interrupted"
        manifest["interruption"]={k:v for k,v in active_operation.items() if k!="started_monotonic"}
        manifest["interruption"].update(error_category=type(exc).__name__,finished_at=utcnow(),
                                       elapsed_seconds=time.monotonic()-active_operation["started_monotonic"])
        if hasattr(exc,"evidence"):manifest["interruption"]["worker_evidence"]=exc.evidence
        raise
    finally:
        cleanup_failed=False
        if worker is not None:
            cleanup=worker.close(timeout=10)
            manifest.setdefault("worker_cleanup",[]).append(cleanup)
            cleanup_failed=cleanup.get("tree_terminated") is not True
            if cleanup_failed:status="interrupted"
        manifest["segments"].append({"started_at":start_wall,"finished_at":utcnow(),"wall_seconds":time.perf_counter()-started})
        manifest.update(status=status,sealed=True,finished_at=utcnow(),expected_turns=len(expected),completed_turns=len(saved),record_order=[[r["session_id"],r["turn_id"]] for r in saved],
                        predictions_sha256=sha(pp.read_bytes()),timings_sha256=sha(tp.read_bytes()),
                        acknowledged_turns=len(saved))
        write_json(mp,manifest)
        if cleanup_failed:raise RuntimeError("worker_tree_cleanup_unverified")
    return manifest

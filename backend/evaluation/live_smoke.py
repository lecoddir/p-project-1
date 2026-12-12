"""Only authorized 2-A live entry: pinned synthetic fixture, persistent limits, no final data."""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import math
import os
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from app.providers.limits import LimitError, SmokeLedger, utc_now
from app.providers.openai_client import OpenAIClient, ProviderError, Settings, MODEL

FIXTURE_SHA256 = "09cacfe3008e7792b7a869d15dbe2ea013b928f52457de6f330647ca08efb06d"
AUTHORIZED_RUN = "20261204_190040_2a_common_foundation"


def check_fixture(directory):
    directory = Path(directory).resolve()
    manifest_path = directory / "manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ProviderError("fixture_not_allowlisted")
    raw = manifest_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FIXTURE_SHA256:
        raise ProviderError("fixture_not_allowlisted")
    manifest = json.loads(raw)
    if manifest.get("version") != "synthetic_2a" or manifest.get("live_session_ids") != ["LIVE_DEMO"]:
        raise ProviderError("fixture_not_allowlisted")
    # The trusted manifest covers gold and strata too. Only open the two inputs
    # needed for this live bundle; a separate offline integrity check covers the rest.
    entries = {i["path"]: i for i in manifest["files"]}
    contents = {}
    for name in ("inputs/LIVE_DEMO.json", "service.json"):
        item = entries[name]
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
            raise ProviderError("fixture_not_allowlisted")
        target = directory / name
        if target.is_symlink() or not target.resolve().is_relative_to(directory):
            raise ProviderError("fixture_not_allowlisted")
        content = target.read_bytes()
        if len(content) != item["bytes"] or hashlib.sha256(content).hexdigest() != item["sha256"]:
            raise ProviderError("fixture_hash_mismatch")
        contents[name] = json.loads(content)
    session = contents["inputs/LIVE_DEMO.json"]
    service = contents["service.json"]
    if session["session_id"] != "LIVE_DEMO" or len(session["turns"]) != 3 or set(service) != {"question"}:
        raise ProviderError("fixture_not_allowlisted")
    return session, service["question"]


async def service_via_app(client, question, run_dir):
    from app import answer_openai, config, db, main
    root = Path(run_dir).resolve()
    if config.APP_MODE != "evaluation" or not config.DATA_DIR.resolve().is_relative_to(root / "test_data") or config.ANSWER_PROVIDER != "openai" or config.ANSWER_MOCK:
        raise ProviderError("service_isolation_required")
    if isinstance(client.ledger, _RemoteBudget):
        client.ledger.channel.call({"op":"model_load","active":True})
    main.holder.start()
    await asyncio.to_thread(main.holder.get, min(120, client.ledger.remaining()))
    if isinstance(client.ledger, _RemoteBudget):
        client.ledger.channel.call({"op":"model_load","active":False})
    if main.holder.judge is None:
        raise ProviderError("local_model_unavailable")
    db.init()
    session = db.create_session("synthetic_2a live service")
    before_tasks = set(main._background)
    events, pieces = [], []
    try:
        with answer_openai.use_client(client):
            response = await main.ask(session["id"], main.AskIn(question=question))
            async for chunk in response.body_iterator:
                text = chunk.decode("utf-8") if isinstance(chunk, bytes) else chunk
                for line in text.split("\n"):
                    if line.startswith("data: "):
                        event = json.loads(line[6:])
                        events.append(event)
                        if event["type"] == "delta":
                            pieces.append(event["text"])
        kinds = [x["type"] for x in events]
        if not kinds or kinds[0] != "node" or kinds[-2:] != ["answer_done", "graph"] or "error" in kinds:
            raise ProviderError("service_validation_failed")
        node = events[0]["node"]
        stored = db.get_node(node["id"])
        combined = "".join(pieces)
        if combined != stored["answer"] or any(m in combined for m in ("[[제목:", "[[요약:", "[[연결:")):
            raise ProviderError("service_validation_failed")
        graph = stored["judge_detail"]["graph_engine"]
        diag = graph["diagnostics"]
        if (graph["engine_id"] != "baseline_openai_replay" or graph["status"] != "resolved"
                or diag.get("validation_issues") or diag.get("degraded") or diag.get("core") != "baseline.core.decide"
                or graph["timing"].get("graph_seconds") is None):
            raise ProviderError("service_graph_validation_failed")
        return {"status": "passed", "event_types": kinds, "answer_sha256": hashlib.sha256(combined.encode()).hexdigest(),
                "delta_matches_saved_answer": True, "metadata_hidden": True,
                "metadata_extra_calls": 0, "usage": answer_openai.last_usage(), "graph_received": True,
                "graph_timing": graph["timing"], "core": diag["core"]}
    finally:
        tasks = set(main._background) - before_tasks
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, default=str)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def verify_live_replay(directory, manifest, fixed):
    expected = [(fixed["session_id"], t["turn_id"]) for t in fixed["turns"]]
    if (manifest.get("status") != "complete" or manifest.get("sealed") is not True
            or manifest.get("completed_turns") != len(expected)):
        raise ProviderError("replay_incomplete")
    def rows(name, hash_field):
        raw = (directory / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest[hash_field]:
            raise ProviderError("replay_hash_mismatch")
        values = [json.loads(line) for line in raw.splitlines()]
        if [(v["session_id"], v["turn_id"]) for v in values] != expected:
            raise ProviderError("replay_identity_mismatch")
        return values
    for record in rows("predictions.jsonl", "predictions_sha256"):
        diag = record["diagnostics"]
        if (record["engine_id"] != "baseline_openai_replay" or record["status"] != "resolved"
                or diag.get("degraded") or diag.get("validation_issues") or diag.get("core") != "baseline.core.decide"):
            raise ProviderError("replay_invalid_or_degraded")
    for t in rows("timings.jsonl", "timings_sha256"):
        if (not t.get("started_at") or not t.get("finished_at") or not math.isfinite(t["graph_seconds"]) or t["graph_seconds"] < 0):
            raise ProviderError("replay_timing_incomplete")


_SMOKE_TARGET = "evaluation.live_smoke:serve_worker"
_OWNER_TARGET = "evaluation.live_smoke:serve_owner"
_RECOVERY_TARGET = "evaluation.live_smoke:serve_recovery"
_SMOKE_SECONDS = 180.0
_CLIENT_CLOSE_SECONDS = 10.0
_CLEANUP_SECONDS = 10.0


class _RemoteBudget:
    """Only the monitor process owns the OS lease and writes reservations."""
    def __init__(self, channel, deadline):
        self.channel = channel
        self.deadline = deadline

    def remaining(self):
        left = self.deadline - time.monotonic()
        if left <= 0:
            raise LimitError("timeout")
        return left

    def begin_request(self, method, deadline):
        self.channel.call({"op":"begin", "method":method, "deadline":deadline})

    def reserve(self, method, purpose, max_output, input_bound):
        return self.channel.call({"op":"reserve", "args":[method,purpose,max_output,input_bound]})

    def before_dispatch(self, index, record):
        self.channel.call({"op":"dispatch", "index":index, "record":record})

    def record(self, index, record):
        self.channel.call({"op":"record", "index":index, "record":record})


async def _sequence(client, payload, channel):
    from .runner import run_replay, _LIVE_REPLAY_TOKEN
    fixture_dir = Path(payload["fixture_dir"])
    output_dir = Path(payload["output_dir"])
    fixed, question = check_fixture(fixture_dir)
    try:
        await client.model_probe()
        channel.call({"op":"availability", "fields":{"account_model_visible":True}})
    except ProviderError as error:
        channel.call({"op":"availability", "fields":{"account_model_visible":False,
                      "model_lookup_error_category":error.category,
                      "model_lookup_only_permission_restriction":error.model_read_only_denied}})
        if not error.model_read_only_denied:
            raise
    await client.inference_probe()
    channel.call({"op":"availability", "fields":{"inference_verified":True}})
    service = await service_via_app(client, question, payload["run_dir"])
    channel.call({"op":"service", "value":service})
    replay = await run_replay(fixture_dir/"inputs",output_dir/"replay",session_ids=["LIVE_DEMO"],offline=False,
                              mode="live",metadata_provider=client.metadata,live_token=_LIVE_REPLAY_TOKEN,
                              run_timeout=min(180,client.ledger.remaining()))
    check_fixture(fixture_dir)
    counts = {purpose:sum(x["purpose"]==purpose for x in client.attempts)
              for purpose in ("probe","service_answer","replay_metadata")}
    if counts != {"probe":1,"service_answer":1,"replay_metadata":3}:
        raise ProviderError("smoke_call_count_mismatch")
    posts = [a for a in client.attempts if a["method"]=="POST"]
    if any(a["status"]!="completed" for a in posts):
        raise ProviderError("smoke_request_failed")
    if any(type(a.get(f)) is not int or a[f]<0 for a in posts for f in ("input_tokens","output_tokens")):
        raise ProviderError("smoke_usage_incomplete")
    if any(a.get("elapsed_seconds") is None or not a.get("started_at") or not a.get("ended_at") for a in client.attempts):
        raise ProviderError("smoke_timing_incomplete")
    if service.get("status")!="passed" or not service.get("graph_received"):
        raise ProviderError("service_validation_failed")
    verify_live_replay(output_dir/"replay",replay,fixed)
    return {"status":"passed","replay":replay,"post_counts":counts}


def serve_worker(channel, payload, client_factory=None):
    if channel.recv() != {"op":"run"}:
        raise ValueError("invalid smoke operation")
    remote = _RemoteBudget(channel, payload["deadline"])
    client = client_factory(remote) if client_factory else OpenAIClient(Settings.from_env(),ledger=remote)
    async def work():
        try:
            return await _sequence(client,payload,channel)
        except Exception as exc:
            return {"status":"failed","error_category":getattr(exc,"category","timeout" if isinstance(exc,TimeoutError) else "smoke_validation_failed")}
        finally:
            # The parent phase deadline kills synchronous SDK close as well.
            close_seconds = min(10.0, float(payload.get("close_seconds", 10.0)))
            channel.call({"op":"client_close", "deadline":time.monotonic()+close_seconds})
            await asyncio.wait_for(client.close(),timeout=min(close_seconds,remote.remaining()))
            channel.call({"op":"client_closed"})
    channel.send(asyncio.run(work()))


def _worker_environment():
    names = {"SYSTEMROOT","WINDIR","COMSPEC","PATH","PATHEXT","USERPROFILE","LOCALAPPDATA","APPDATA",
             "SYSTEMDRIVE","TEMP","TMP","LINKTOMAP_MODE","DATA_DIR","MODELS_DIR","JUDGE_WEIGHTS",
             "JUDGE_MODE","GRAPH_ENGINE","HF_HOME","ANSWER_PROVIDER","ANSWER_MODEL","OPENAI_API_KEY","ANSWER_API_KEY",
             "ANSWER_BASE_URL","ANSWER_EXTRA_BODY"}
    env = {k:v for k,v in os.environ.items() if k.upper() in names}
    env.update(PYTHONDONTWRITEBYTECODE="1",PYTHONUTF8="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    return env


class _LedgerEvents:
    def __init__(self, guard, ledger, availability, result, upstream=None):
        self.guard, self.ledger = guard, ledger
        self.availability, self.result = availability, result
        self.active = None
        self.upstream = upstream

    def phase(self, deadline):
        if self.upstream is not None:
            self.upstream.call({"op":"phase", "deadline":deadline})
        self.guard.set_phase_deadline(deadline)

    def __call__(self, msg):
        op = msg["op"]
        self.ledger.remaining()
        if op == "begin":
            cap = 15 if msg["method"]=="GET" else 30
            self.phase(min(float(msg["deadline"]),time.monotonic()+cap))
        elif op == "reserve":
            if self.active is not None:
                raise LimitError("concurrent_request")
            index = self.ledger.reserve(*msg["args"])
            self.active = (index,time.monotonic())
            return index
        elif op in ("dispatch","record"):
            if self.active is None or self.active[0] != msg["index"]:
                raise LimitError("attempt_identity")
            if op == "dispatch":
                self.ledger.before_dispatch(msg["index"],msg["record"])
            else:
                self.ledger.record(msg["index"],msg["record"])
                self.active = None
                self.phase(None)
        elif op=="availability":
            self.availability.update(msg["fields"])
        elif op=="service":
            self.result["service"] = msg["value"]
        elif op=="model_load":
            self.phase(time.monotonic()+120 if msg["active"] else None)
        elif op=="client_close":
            self.phase(min(float(msg["deadline"]),time.monotonic()+10))
        elif op=="client_closed":
            self.phase(None)
        else:
            raise ValueError("unknown smoke operation")

    def finalize_interrupted(self, category):
        if self.active is None:
            return
        index,started = self.active
        self.ledger.record(index,{"status":category,"elapsed_seconds":time.monotonic()-started,"ended_at":utc_now(),
                                  "sent":self.ledger.data["attempts"][index].get("sent",False)})
        self.active = None


def _authorized_directory():
    return Path(__file__).resolve().parents[3] / "_project_control" / "development_runs" / AUTHORIZED_RUN


class _OwnedLedger(SmokeLedger):
    """One killable writer, with conservative in-memory checkpoints upstream."""
    def __init__(self, directory, fixture_hash, *, channel, nonce, run_seconds):
        self.channel, self.nonce = channel, nonce
        self.active_index = None
        self.phase = "lease"
        super().__init__(directory, fixture_hash)
        self.RUN_SECONDS = min(180.0, run_seconds)

    def checkpoint(self, durable):
        self.channel.call({"op":"checkpoint", "data":self.data, "durable":durable,
                           "active_index":self.active_index, "phase":self.phase})

    def _save(self):
        self.data["execution_nonce"] = self.nonce
        self.checkpoint(False)
        super()._save()
        self.checkpoint(True)

    def reserve(self, *args):
        self.active_index = len(self.data["attempts"])
        self.phase = "reserve"
        return super().reserve(*args)

    def before_dispatch(self, index, record):
        self.active_index, self.phase = index, "dispatch"
        super().before_dispatch(index, record)

    def record(self, index, record):
        self.active_index, self.phase = index, "record"
        super().record(index, record)
        self.active_index, self.phase = None, "idle"
        self.checkpoint(True)


def _attempt_summary(data):
    attempts = data.get("attempts", []) if data else []
    return {"attempts":attempts, "api_get_attempts":sum(a["method"]=="GET" for a in attempts),
            "api_post_attempts":sum(a["method"]=="POST" for a in attempts),
            "usage_unknown_attempts":sum(a["method"]=="POST" and any(a.get(k) is None for k in ("input_tokens","output_tokens")) for a in attempts),
            "cumulative_attempts":len(attempts), "reserved_cost_usd":sum(a["reserved_cost_usd"] for a in attempts)}


async def _run_owned(fixture_dir, output_dir, *, run_dir, authorized, channel, payload):
    """All filesystem access, SDK work and ledger mutation live in this tree."""
    from .process_guard import GuardedProcess, GuardTimeout
    authorized = Path(authorized)
    run_dir, output_dir = Path(run_dir).resolve(), Path(output_dir).resolve()
    if run_dir != authorized.resolve() or not output_dir.is_relative_to(run_dir):
        raise ProviderError("run_not_authorized")
    if not (run_dir/"artifacts").resolve().is_relative_to(run_dir):
        raise ProviderError("service_isolation_required")
    fixed, _ = check_fixture(fixture_dir)
    if os.environ.get("LINKTOMAP_MODE") != "evaluation" or not os.environ.get("DATA_DIR") or not Path(os.environ["DATA_DIR"]).resolve().is_relative_to(run_dir / "test_data"):
        raise ProviderError("service_isolation_required")
    availability = {"model":MODEL,"official_model_verified":True,
                    "official_sources":["https://developers.openai.com/api/docs/models/gpt-6-luna",
                                        "https://github.com/openai/openai-python#retries"],
                    "account_model_visible":"NOT_VERIFIED","inference_verified":False}
    result = {"status":"not_verified","fixture_manifest_sha256":FIXTURE_SHA256,
              "fixed_qa_sha256":hashlib.sha256(json.dumps(fixed,ensure_ascii=False,sort_keys=True).encode()).hexdigest(),
              "final_dataset_inference_performed":False,"response_cache_enabled":False}
    ledger = _OwnedLedger(run_dir/"artifacts",FIXTURE_SHA256,channel=channel,
                          nonce=payload["nonce"],run_seconds=payload["run_seconds"])
    started = time.monotonic()
    cancelled = None
    try:
        with ledger.lease():
            # Claim an unfinished historical budget only after the exclusive
            # lease succeeds. A closed historical ledger never reaches here.
            ledger._save()
            channel.call({"op":"bundle_deadline", "deadline":ledger.deadline})
            guard = None
            events = None
            try:
                Settings.from_env()
                child_payload = {"run_dir":str(run_dir),"output_dir":str(output_dir),"fixture_dir":str(Path(fixture_dir).resolve()),
                                 "deadline":ledger.deadline,"close_seconds":payload["close_seconds"]}
                guard = GuardedProcess(target=payload["smoke_target"],bootstrap_payload=child_payload,env=_worker_environment(),
                                       cwd=Path(__file__).resolve().parents[1],deadline=ledger.deadline,
                                       cleanup_deadline=ledger.deadline+payload["cleanup_seconds"])
                events = _LedgerEvents(guard,ledger,availability,result,upstream=channel)
                guard.start(timeout=min(ledger.remaining(),15))
                result.update(await guard.request({"op":"run"},timeout=ledger.remaining(),on_event=events))
            except (Exception, asyncio.CancelledError) as exc:
                if isinstance(exc,asyncio.CancelledError):
                    cancelled=exc
                category = ("cancelled" if cancelled is not None else "timeout" if isinstance(exc,(GuardTimeout,TimeoutError))
                            else getattr(exc,"category",type(exc).__name__))
                result.update(status="failed",error_category=category)
            finally:
                try:
                    if guard:
                        result["supervision"] = guard.close(timeout=10)
                        if not result["supervision"].get("tree_terminated"):
                            result.update(status="failed",cleanup_error="worker_tree_exit_unverified")
                except Exception as exc:
                    result.update(status="failed",cleanup_error=type(exc).__name__)
                if events:
                    events.finalize_interrupted(result.get("error_category","interrupted"))
                ledger.close_bundle(failed=result["status"]!="passed")
                result.update(elapsed_seconds=time.monotonic()-started,version=OpenAIClient.version_info(),
                              **_attempt_summary(ledger.data))
                result["measurement_status"]="complete" if result["status"]=="passed" and not result["usage_unknown_attempts"] else "incomplete"
                _write(output_dir/"model_availability.json",availability)
                _write(output_dir/"smoke_result.json",result)
    except LimitError as exc:
        # A closed/in-use historical RUN and its measurements remain immutable.
        result.update(status="failed",error_category=exc.category)
    if cancelled is not None:
        raise cancelled
    return result


def serve_owner(channel, payload):
    if channel.recv() != {"op":"run"}:
        raise ValueError("invalid smoke owner operation")
    try:
        result = asyncio.run(_run_owned(payload["fixture_dir"],payload["output_dir"],
            run_dir=payload["run_dir"],authorized=payload["authorized"],channel=channel,payload=payload))
    except ProviderError as exc:
        result = {"preflight_error":exc.category}
    channel.send(result)


@contextmanager
def _recovery_lease(path):
    """Recovery never creates/replaces the owner's lock or starts any client."""
    stream = path.open("r+b")
    leased = False
    try:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(stream,fcntl.LOCK_EX | fcntl.LOCK_NB)
        leased = True
        yield
    finally:
        if leased:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
            else:
                fcntl.flock(stream,fcntl.LOCK_UN)
        stream.close()


def _interrupted_data(checkpoint, category, nonce):
    data = copy.deepcopy(checkpoint.get("data") or {})
    if data.get("execution_nonce") != nonce:
        return None
    for index, attempt in enumerate(data.get("attempts", [])):
        if index == checkpoint.get("active_index") or attempt.get("status") in ("reserved_before_send","dispatch_started"):
            attempt.update(status=category, ended_at=utc_now(), sent=attempt.get("sent",False))
            try:
                started = datetime.fromisoformat(attempt["started_at"])
                attempt["elapsed_seconds"] = max(0.0,(datetime.now(timezone.utc)-started).total_seconds())
            except (KeyError,ValueError):
                attempt["elapsed_seconds"] = None
            # dispatch_started means transport permission was issued; it is
            # not proof that the remote server received or billed the request.
            if attempt.get("sent") and attempt.get("output_tokens") is None:
                attempt["dispatch_outcome"] = "unknown"
    data.update(aborted=True, finished=False, finished_at=utc_now())
    return data


def serve_recovery(channel, payload):
    """Bounded, API-free finalization after the whole prior owner tree exited."""
    if channel.recv() != {"op":"recover"}:
        raise ValueError("invalid recovery operation")
    result = payload["result"]
    run_dir = Path(payload["run_dir"]).resolve()
    output_dir = Path(payload["output_dir"]).resolve()
    artifacts = run_dir/"artifacts"
    if not output_dir.is_relative_to(run_dir) or not artifacts.resolve().is_relative_to(run_dir):
        raise ValueError("recovery isolation required")
    data = _interrupted_data(payload["checkpoint"],result["error_category"],payload["nonce"])
    if data is None:
        channel.send({**result,"persistence_status":"unclaimed_owner_preserved"})
        return
    try:
        with _recovery_lease(artifacts/"smoke_ledger.lock"):
            ledger = SmokeLedger(artifacts,FIXTURE_SHA256)
            if ledger.path.exists():
                disk = json.loads(ledger.path.read_bytes())
                if disk.get("execution_nonce") != payload["nonce"] or disk.get("fixture_manifest_sha256") != FIXTURE_SHA256:
                    raise ValueError("recovery_owner_mismatch")
                prior = [(a["attempt_index"],a["method"],a["purpose"]) for a in disk["attempts"]]
                current = [(a["attempt_index"],a["method"],a["purpose"]) for a in data["attempts"]]
                if prior != current[:len(prior)]:
                    raise ValueError("recovery_attempt_mismatch")
            ledger.data = data
            ledger._save()
            # An interrupted append can leave a partial final line. Rebuild
            # from the preserved single-owner ledger, once per attempt index.
            temporary = ledger.attempts_path.with_suffix(".jsonl.tmp")
            with temporary.open("w",encoding="utf-8",newline="\n") as stream:
                for attempt in data["attempts"]:
                    stream.write(json.dumps(attempt,ensure_ascii=False)+"\n")
                stream.flush(); os.fsync(stream.fileno())
            os.replace(temporary,ledger.attempts_path)
            result.update(_attempt_summary(data),persistence_status="recovered_without_api",measurement_status="incomplete")
            _write(output_dir/"smoke_result.json",result)
    except Exception as exc:
        result.update(persistence_status="failed",persistence_error=type(exc).__name__)
    channel.send(result)


async def run_smoke(fixture_dir, output_dir, *, run_dir):
    """Outer controller performs no ledger/result I/O and never owns an SDK."""
    from .process_guard import GuardedProcess, GuardTimeout
    # Resolve filesystem identities inside the supervised owner. This caller
    # only constructs strings and handles bounded control messages in memory.
    authorized = str(_authorized_directory().absolute())
    run_dir, output_dir = str(Path(run_dir).absolute()), str(Path(output_dir).absolute())
    if run_dir != authorized:
        raise ProviderError("run_not_authorized")
    seconds = min(180.0,float(_SMOKE_SECONDS))
    close_seconds = min(10.0,float(_CLIENT_CLOSE_SECONDS))
    cleanup_seconds = min(10.0,float(_CLEANUP_SECONDS))
    if seconds <= 0 or close_seconds <= 0 or cleanup_seconds <= 0:
        raise ValueError("positive supervision limits required")
    start = time.monotonic()
    deadline = start + seconds
    nonce = uuid.uuid4().hex
    payload = {"fixture_dir":str(Path(fixture_dir).absolute()),"output_dir":output_dir,"run_dir":run_dir,
               "authorized":authorized,"nonce":nonce,"run_seconds":seconds,"close_seconds":close_seconds,
               "cleanup_seconds":cleanup_seconds,"smoke_target":_SMOKE_TARGET}
    guard = GuardedProcess(target=_OWNER_TARGET,bootstrap_payload=payload,env=_worker_environment(),
                           cwd=Path(__file__).resolve().parents[1],deadline=deadline,cleanup_deadline=deadline+cleanup_seconds)
    checkpoint = {}
    phase_deadline = None
    def observe(msg):
        nonlocal checkpoint, phase_deadline, deadline
        if msg["op"] == "checkpoint":
            checkpoint = msg
        elif msg["op"] == "phase":
            phase_deadline = msg["deadline"]
            guard.set_phase_deadline(phase_deadline)
        elif msg["op"] == "bundle_deadline":
            deadline = min(deadline,float(msg["deadline"]))
            guard.deadline = deadline
            guard.cleanup_deadline = min(guard.cleanup_deadline,deadline+cleanup_seconds)
            guard.set_phase_deadline(phase_deadline)
        else:
            raise ValueError("unknown owner event")
    cancelled = None
    result = None
    failure = None
    expired_deadline = None
    try:
        guard.start(timeout=min(seconds,15))
        result = await guard.request({"op":"run"},timeout=max(.001,deadline-time.monotonic()),on_event=observe)
    except (Exception,asyncio.CancelledError) as exc:
        cancelled = exc if isinstance(exc,asyncio.CancelledError) else None
        category = "cancelled" if cancelled else "timeout" if isinstance(exc,(GuardTimeout,TimeoutError)) else getattr(exc,"category",type(exc).__name__)
        failure = category
        expired_deadline = getattr(exc,"evidence",{}).get("expired_deadline")
        data = _interrupted_data(checkpoint,category,nonce)
        result = {"status":"failed","error_category":category,"measurement_status":"incomplete",
                  "fixture_manifest_sha256":FIXTURE_SHA256,"final_dataset_inference_performed":False,
                  "response_cache_enabled":False,**_attempt_summary(data)}
    finally:
        try:
            supervision = guard.close(timeout=cleanup_seconds)
        except Exception as exc:
            supervision = guard.cleanup or {"tree_terminated":False,"error_type":type(exc).__name__}
            failure = failure or "worker_cleanup_unverified"
            result = {**(result or {}),"status":"failed","error_category":failure,"measurement_status":"incomplete"}
        if result is not None:
            result["outer_supervision"] = supervision
    if result.get("preflight_error"):
        raise ProviderError(result["preflight_error"])
    if failure:
        result["supervision"] = supervision
        # Share one ten-second cleanup allowance across termination and the
        # recovery-only writer. No worker/SDK is ever restarted for recovery.
        anchor = time.monotonic()-supervision.get("cleanup_seconds",0)
        if failure == "timeout":
            anchor = min(anchor,deadline,expired_deadline if expired_deadline is not None else deadline,
                         phase_deadline if phase_deadline is not None else deadline)
        cleanup_end = anchor + cleanup_seconds
        if checkpoint and supervision.get("tree_terminated") and time.monotonic() < cleanup_end:
            recovery = GuardedProcess(target=_RECOVERY_TARGET,
                bootstrap_payload={**payload,"checkpoint":checkpoint,"result":result},
                env=_worker_environment(),cwd=Path(__file__).resolve().parents[1],deadline=cleanup_end,
                cleanup_deadline=cleanup_end)
            try:
                recovery.start(timeout=min(3,max(.001,cleanup_end-time.monotonic())))
                result = await recovery.request({"op":"recover"},timeout=max(.001,cleanup_end-time.monotonic()))
            except (Exception,asyncio.CancelledError) as exc:
                if isinstance(exc,asyncio.CancelledError):
                    cancelled = exc
                result.update(persistence_status="unverified",persistence_error=type(exc).__name__)
            finally:
                try:
                    result["recovery_supervision"] = recovery.close(timeout=max(.001,cleanup_end-time.monotonic()))
                except Exception as exc:
                    result["recovery_supervision"] = recovery.cleanup
                    result.update(persistence_status="unverified",cleanup_error=type(exc).__name__)
        else:
            result["persistence_status"] = "unverified"
    result["controller_elapsed_seconds"] = time.monotonic()-start
    if cancelled is not None:
        raise cancelled
    return result

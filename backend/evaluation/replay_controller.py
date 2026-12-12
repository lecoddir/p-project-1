"""Replay coordinator isolation: prediction persistence is inside the owned Job.

Only control messages and parent-owned metadata callbacks run outside the worker.
After a timeout, a separate guarded recovery worker may roll back only a durable,
explicit pending append. Kill plus recovery share one ten-second cleanup budget.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import hashlib
import inspect
import math
import os
from pathlib import Path
import time
import uuid
import threading
import stat
import tempfile

from .process_guard import CLEANUP_SECONDS, GuardedProcess, GuardError, GuardTimeout, clean_environment

CONTROLLER_TARGET = "evaluation.replay_controller:controller_serve"
RECOVERY_TARGET = "evaluation.replay_controller:recovery_serve"
_OUTPUTS_HELD = set()
_OUTPUTS_LOCK = threading.Lock()


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _remote_failure(reply):
    """Reconstruct only documented local exception classes, never raw messages."""
    kind = reply.get("error_type")
    if kind == "DatasetContractError":
        from .dataset_loader import DatasetContractError
        return DatasetContractError("replay input or resume validation failed")
    if kind == "ValueError":
        return ValueError("replay input validation failed")
    if kind == "CancelledError":
        return asyncio.CancelledError("replay worker cancelled")
    if kind == "GuardTimeout":
        return GuardTimeout()
    return GuardError(reply.get("error_category", "replay_worker_failed"), {"worker_error_type": kind})


class _OutputLease:
    """Cross-process output ownership without parent-side filesystem writes."""
    def __init__(self, output_dir):
        self.output_dir = os.path.normcase(str(Path(output_dir).resolve()))
        self.handle = None
        self.fd = None
    def __enter__(self):
        # Windows mutexes are recursive for the owning thread. Two async tasks
        # on one event loop still need an explicit process-local exclusion.
        with _OUTPUTS_LOCK:
            if self.output_dir in _OUTPUTS_HELD:
                raise GuardError("concurrent_replay_output")
            _OUTPUTS_HELD.add(self.output_dir)
        try:
            return self._acquire_windows() if os.name == "nt" else self._acquire_posix()
        except BaseException:
            with _OUTPUTS_LOCK:
                _OUTPUTS_HELD.discard(self.output_dir)
            raise
    def _acquire_posix(self):
        import fcntl
        uid = os.getuid()
        directory = Path(tempfile.gettempdir()) / ("linktomap-replay-locks-" + str(uid))
        directory.mkdir(mode=0o700, exist_ok=True)
        info = directory.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != uid or info.st_mode & 0o077:
            raise GuardError("unsafe_output_lock_directory")
        filename = hashlib.sha256(self.output_dir.encode("utf-8")).hexdigest() + ".lock"
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
        self.fd = os.open(directory / filename, flags, 0o600)
        try:
            info = os.fstat(self.fd)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != uid or info.st_nlink != 1 or info.st_mode & 0o077:
                raise GuardError("unsafe_output_lock_file")
            try:
                fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise GuardError("concurrent_replay_output") from None
            return self
        except BaseException:
            os.close(self.fd)
            self.fd = None
            raise
    def _acquire_windows(self):
        import ctypes as c
        from ctypes import wintypes as w
        self.kernel = c.WinDLL("kernel32", use_last_error=True)
        signatures = {"CreateMutexW": ([c.c_void_p, w.BOOL, w.LPCWSTR], w.HANDLE),
                      "WaitForSingleObject": ([w.HANDLE, w.DWORD], w.DWORD),
                      "ReleaseMutex": ([w.HANDLE], w.BOOL), "CloseHandle": ([w.HANDLE], w.BOOL)}
        for name, (args, result) in signatures.items():
            getattr(self.kernel, name).argtypes = args
            getattr(self.kernel, name).restype = result
        name = "Local\\LinkToMapReplay_" + hashlib.sha256(self.output_dir.encode("utf-8")).hexdigest()
        self.handle = self.kernel.CreateMutexW(None, False, name)
        if not self.handle:
            raise GuardError("output_lease_unavailable")
        status = self.kernel.WaitForSingleObject(self.handle, 0)
        if status not in (0, 0x80):
            self.kernel.CloseHandle(self.handle)
            self.handle = None
            raise GuardError("concurrent_replay_output")
        return self
    def __exit__(self, *_):
        if self.handle:
            self.kernel.ReleaseMutex(self.handle)
            self.kernel.CloseHandle(self.handle)
            self.handle = None
        if self.fd is not None:
            import fcntl
            fcntl.flock(self.fd, fcntl.LOCK_UN)
            os.close(self.fd)
            self.fd = None
            # Keep the inode: unlinking a lock file would race another owner.
        with _OUTPUTS_LOCK:
            _OUTPUTS_HELD.discard(self.output_dir)


def controller_serve(channel, payload):
    from .runner import _run_replay, _LIVE_REPLAY_TOKEN
    request = channel.recv()
    options = dict(request["options"])
    options["input_dir"] = Path(options["input_dir"])
    options["output_dir"] = Path(options["output_dir"])
    if options["mode"] in ("live","5a","5b"):
        options["live_token"] = _LIVE_REPLAY_TOKEN

    async def metadata(*args, **kwargs):
        return channel.call({"event": "metadata", "args": args, "kwargs": kwargs})

    def phase(event):
        channel.event({"event": "replay_phase", **event})

    options["metadata_provider"] = metadata if payload.get("parent_metadata") else None
    if options["mode"]=="operator-window":
        async def operation(message):
            return channel.call({"event":"operator_rpc","message":message})
        options["operation_rpc"]=operation
    options["supervisor_event"] = phase
    options["supervisor_owner"] = payload["owner_nonce"]
    try:
        manifest = asyncio.run(_run_replay(**options))
        channel.send({"ok": True, "manifest": manifest})
    except BaseException as error:
        channel.send({"ok": False, "error_category": getattr(error, "category", type(error).__name__),
                      "error_type": type(error).__name__})


def recovery_serve(channel, payload):
    from .runner import rollback_pending_append
    request = channel.recv()
    manifest = rollback_pending_append(Path(request["output_dir"]), request["reason"],
        expected_owner=request["owner_nonce"], expected_run_id=request.get("run_id"),
        pending_override=request.get("pending_override"))
    if manifest is None:
        channel.send({"status": "not_started", "sealed": False, "completed_turns": 0,
                      "recovery_verified": True, "no_manifest_created": True})
        return
    if manifest.get("status") == "complete":
        channel.send({"status": "complete", "sealed": manifest.get("sealed"),
                      "recovery_verified": True, "preserved_complete": True})
        return
    if not isinstance(manifest, dict) or manifest.get("status") != "interrupted" or not manifest.get("sealed"):
        raise RuntimeError("recovery_not_sealed_interrupted")
    channel.send({"status": manifest["status"], "sealed": manifest["sealed"],
                  "completed_turns": manifest.get("completed_turns"), "recovery_verified": True})


async def guarded_replay(payload, *, metadata_provider=None, operation=None):
    if payload.get("offline") and metadata_provider is not None:
        raise GuardError("offline_parent_metadata_forbidden")
    with _OutputLease(payload["output_dir"]):
        return await _guarded_replay(payload, metadata_provider=metadata_provider, operation=operation)


async def _guarded_replay(payload, *, metadata_provider=None, operation=None):
    # Factory/config validation is performed by the public runner before this
    # function; all filesystem validation and persistence happen in its worker.
    options = dict(payload)
    run_seconds = options["run_timeout"]
    if not 0 < run_seconds <= 900:
        raise ValueError("bounded replay run deadline required")
    started = time.monotonic()
    started_at = _utc_now()
    deadline = started + run_seconds
    owner_nonce = uuid.uuid4().hex
    run_id = None
    pending_override = None
    environment = clean_environment()
    if options["mode"] in ("5a","5b") and os.environ.get("OPENAI_API_KEY"):
        # This protected coordinator owns the provider. Its compute child uses worker_environment().
        environment["OPENAI_API_KEY"]=os.environ["OPENAI_API_KEY"]
    controller = GuardedProcess(target=CONTROLLER_TARGET,
        bootstrap_payload={"parent_metadata": metadata_provider is not None, "owner_nonce": owner_nonce},
        env=environment, cwd=Path(__file__).resolve().parents[1], deadline=deadline)
    phase_state = {"kind": "controller_start", "started_monotonic": started}
    mutation_observed = False

    async def callback(event):
        nonlocal mutation_observed, run_id, pending_override
        if event.get("event")=="operator_rpc":
            if options["mode"]!="operator-window" or operation is None:raise GuardError("ungranted_operator_rpc")
            return await operation(event["message"])
        if event.get("event") == "metadata":
            if metadata_provider is None:
                raise GuardError("unexpected_metadata_callback")
            result = metadata_provider(*event.get("args", []), **event.get("kwargs", {}))
            return await result if inspect.isawaitable(result) else result
        if event.get("event") != "replay_phase":
            raise GuardError("unexpected_controller_event")
        kind = event.get("kind")
        if operation is not None and kind=="turn_started":
            await operation({"event":"activate","turn":event["turn_id"],"session":event["session_id"]})
        mutation_observed = True
        if kind == "checkpoint":
            checkpoint = event.get("manifest", {})
            run_id = checkpoint.get("run_id", run_id)
            if checkpoint.get("pending_append"):
                pending_override = checkpoint["pending_append"]
            return None
        phase_state.clear()
        phase_state.update(event)
        phase_state["observed_at"] = _utc_now()
        phase_state["observed_monotonic"] = time.monotonic()
        if kind in ("init_started", "turn_started", "request_started", "request_returned"):
            # Child and parent use the same system monotonic clock. A phase can
            # shorten the outer cap, never extend its independent run deadline.
            phase_deadline = event.get("deadline")
            if type(phase_deadline) not in (int, float) or not math.isfinite(phase_deadline) or phase_deadline <= 0:
                raise GuardError("invalid_controller_phase_deadline")
            controller.set_phase_deadline(min(deadline, phase_deadline))
        elif kind in ("phase_done", "turn_committed"):
            controller.set_phase_deadline(None)
            if kind == "turn_committed":
                pending_override = None
        else:
            raise GuardError("unknown_controller_phase")
        return None

    try:
        controller.start(timeout=min(5, max(.001, deadline - time.monotonic())))
        reply = await controller.request({"options": options}, timeout=max(.001, deadline - time.monotonic()), on_event=callback)
        if reply.get("ok") is not True:
            raise _remote_failure(reply)
        controller.close()
        result = dict(reply["manifest"])
        result["supervisor_timing"] = {"elapsed_seconds": time.monotonic() - started,
            "started_at": started_at, "finished_at": _utc_now(),
            "scope": "outer_start_through_sealed_manifest_and_verified_job_cleanup",
            "cleanup": controller.cleanup}
        return result
    except BaseException as error:
        # close() does no output I/O, and fails closed unless the original whole
        # Job has exited. Only then may a separate recovery writer start.
        cleanup = controller.close()
        observed = time.monotonic()
        observed_at = _utc_now()
        evidence = dict(getattr(error, "evidence", {}))
        phase_started = phase_state.get("started_monotonic")
        phase_elapsed = (observed - phase_started) if type(phase_started) in (int, float) and math.isfinite(phase_started) else None
        cutoff = evidence.get("expired_deadline")
        timing = {"run_started_at": started_at, "failure_observed_at": observed_at,
                  "failure_observed_monotonic": observed, "run_elapsed_seconds": observed - started,
                  "phase_started_at": phase_state.get("started_at"), "phase_started_monotonic": phase_started,
                  "phase_deadline_monotonic": phase_state.get("deadline"), "cutoff_monotonic": cutoff,
                  "phase_elapsed_seconds": phase_elapsed,
                  "phase_deadline_seconds": cutoff - phase_started if cutoff is not None and phase_elapsed is not None else None}
        evidence.update(controller_cleanup=cleanup, phase=dict(phase_state),
                        replay_elapsed_seconds=observed - started, **timing)
        if not mutation_observed and not isinstance(error, (GuardTimeout, asyncio.CancelledError)):
            if isinstance(error, ValueError):
                error.evidence = evidence
                raise error
            raise GuardError(getattr(error, "category", type(error).__name__), evidence) from None
        failure_at = evidence.get("expired_deadline") or time.monotonic()
        cleanup_deadline = failure_at + CLEANUP_SECONDS
        if not cleanup.get("tree_terminated"):
            raise GuardError("controller_cleanup_unverified", evidence) from None
        remaining = cleanup_deadline - time.monotonic()
        if remaining <= 0:
            raise GuardError("replay_recovery_budget_exhausted", evidence) from None
        recovery = GuardedProcess(target=RECOVERY_TARGET, env=environment,
            cwd=Path(__file__).resolve().parents[1], deadline=cleanup_deadline,
            cleanup_deadline=cleanup_deadline)
        try:
            recovery.start(timeout=min(5, max(.001, cleanup_deadline - time.monotonic())))
            repaired = await recovery.request({"output_dir": options["output_dir"],
                "owner_nonce": owner_nonce, "run_id": run_id,
                "pending_override": pending_override,
                "reason": {"category": getattr(error, "category", type(error).__name__),
                           **timing, "phase": dict(phase_state)}},
                timeout=max(.001, cleanup_deadline - time.monotonic()))
            evidence["recovery"] = repaired
        except BaseException as recovery_error:
            evidence["recovery"] = {"recovery_verified": False,
                                    "error_category": getattr(recovery_error, "category", type(recovery_error).__name__)}
        finally:
            try:
                evidence["recovery_cleanup"] = recovery.close(timeout=max(.001, cleanup_deadline - time.monotonic()))
            except GuardError as recovery_error:
                evidence["recovery_cleanup"] = recovery_error.evidence.get("cleanup")
                evidence["recovery"]["recovery_verified"] = False
        evidence["cleanup_total_seconds"] = time.monotonic() - failure_at
        if isinstance(error, asyncio.CancelledError):
            error.evidence = evidence
            raise error
        if not evidence.get("recovery", {}).get("recovery_verified"):
            raise GuardError("replay_recovery_unverified", evidence) from None
        if isinstance(error, GuardTimeout) or getattr(error, "category", "") in ("timeout", "TimeoutError"):
            raise GuardTimeout(evidence) from None
        if isinstance(error, ValueError):
            error.evidence = evidence
            raise error
        raise GuardError(getattr(error, "category", type(error).__name__), evidence) from None

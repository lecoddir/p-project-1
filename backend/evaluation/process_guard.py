"""Independent process deadlines with pre-import Windows Job ownership.

Workers are trusted application code, not an OS security sandbox. No site/project
code executes before the bootstrap gate is owned by a kill-on-close Job Object.
The watchdog is independent of both asyncio loops and blocking pipe operations.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import inspect
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time

MAX_MESSAGE_BYTES = 16 * 1024 * 1024
CLEANUP_SECONDS = 10.0


class GuardError(RuntimeError):
    def __init__(self, category, evidence=None):
        self.category = category
        self.evidence = evidence or {}
        super().__init__(category)


class GuardTimeout(GuardError):
    def __init__(self, evidence=None):
        super().__init__("timeout", evidence)


def clean_environment(source=None):
    """Default compute worker environment excludes inherited API credentials."""
    source = os.environ if source is None else source
    return {k: v for k, v in source.items()
            if not any(word in k.upper() for word in ("API_KEY", "AUTH_TOKEN", "ANTHROPIC", "GROQ", "OPENAI"))}


class _WindowsJob:
    def __init__(self):
        import ctypes as c
        from ctypes import wintypes as w
        class Limits(c.Structure):
            _fields_ = [("PerProcessUserTimeLimit", c.c_int64), ("PerJobUserTimeLimit", c.c_int64),
                        ("LimitFlags", w.DWORD), ("MinimumWorkingSetSize", c.c_size_t),
                        ("MaximumWorkingSetSize", c.c_size_t), ("ActiveProcessLimit", w.DWORD),
                        ("Affinity", c.c_size_t), ("PriorityClass", w.DWORD), ("SchedulingClass", w.DWORD)]
        class IO(c.Structure):
            _fields_ = [(name, c.c_uint64) for name in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                                                        "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]
        class Extended(c.Structure):
            _fields_ = [("BasicLimitInformation", Limits), ("IoInfo", IO),
                        ("ProcessMemoryLimit", c.c_size_t), ("JobMemoryLimit", c.c_size_t),
                        ("PeakProcessMemoryUsed", c.c_size_t), ("PeakJobMemoryUsed", c.c_size_t)]
        class Accounting(c.Structure):
            _fields_ = [(name, c.c_int64) for name in ("TotalUserTime", "TotalKernelTime", "ThisPeriodTotalUserTime", "ThisPeriodTotalKernelTime")] + [
                (name, w.DWORD) for name in ("TotalPageFaultCount", "TotalProcesses", "ActiveProcesses", "TotalTerminatedProcesses")]
        kernel = c.WinDLL("kernel32", use_last_error=True)
        signatures = {
            "CreateJobObjectW": ([c.c_void_p, w.LPCWSTR], w.HANDLE),
            "SetInformationJobObject": ([w.HANDLE, c.c_int, c.c_void_p, w.DWORD], w.BOOL),
            "AssignProcessToJobObject": ([w.HANDLE, w.HANDLE], w.BOOL),
            "OpenProcess": ([w.DWORD, w.BOOL, w.DWORD], w.HANDLE),
            "TerminateJobObject": ([w.HANDLE, w.UINT], w.BOOL),
            "QueryInformationJobObject": ([w.HANDLE, c.c_int, c.c_void_p, w.DWORD, c.c_void_p], w.BOOL),
            "CloseHandle": ([w.HANDLE], w.BOOL),
        }
        for name, (args, result) in signatures.items():
            getattr(kernel, name).argtypes = args
            getattr(kernel, name).restype = result
        self.c, self.kernel, self.accounting = c, kernel, Accounting
        self.handle = kernel.CreateJobObjectW(None, None)
        if not self.handle:
            raise GuardError("job_creation_failed")
        limits = Extended()
        limits.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not kernel.SetInformationJobObject(self.handle, 9, c.byref(limits), c.sizeof(limits)):
            self.close()
            raise GuardError("job_configuration_failed")

    def assign(self, pid):
        process = self.kernel.OpenProcess(0x0100 | 0x0001, False, pid)
        if not process:
            raise GuardError("job_process_access_failed")
        try:
            if not self.kernel.AssignProcessToJobObject(self.handle, process):
                raise GuardError("job_assignment_failed")
        finally:
            self.kernel.CloseHandle(process)

    def terminate(self):
        if self.handle and not self.kernel.TerminateJobObject(self.handle, 124):
            raise GuardError("job_termination_failed")

    def active(self):
        info = self.accounting()
        if not self.kernel.QueryInformationJobObject(self.handle, 1, self.c.byref(info), self.c.sizeof(info), None):
            raise GuardError("job_query_failed")
        return int(info.ActiveProcesses)

    def close(self):
        if self.handle:
            self.kernel.CloseHandle(self.handle)
            self.handle = None


class GuardedProcess:
    def __init__(self, *, target, bootstrap_payload=None, env=None, cwd=None, deadline=None, cleanup_deadline=None, windows_role=None):
        self.windows_role = windows_role
        if not isinstance(target, str) or ":" not in target:
            raise ValueError("target must be module:callable")
        self.target, self.payload = target, {} if bootstrap_payload is None else bootstrap_payload
        self.env = clean_environment() if env is None else dict(env)
        self.cwd = str(Path(cwd).resolve()) if cwd else os.getcwd()
        self.deadline = deadline
        self.cleanup_deadline = cleanup_deadline
        self._expired_deadline = None
        self.process, self.job, self.pid = None, None, None
        self._assigned = False
        self._queue = queue.Queue()
        self._condition = threading.Condition()
        self._close_lock = threading.Lock()
        self._request_lock = threading.Lock()
        self._request_deadline = self._phase_deadline = None
        self._closed = self._timed_out = False
        self._cleanup = None
        self._futures = set()
        self._started = None
        self._reader = self._watcher = None

    def _evidence(self):
        return {"pid": self.pid, "elapsed_seconds": time.monotonic() - self._started if self._started else 0,
                "cleanup": self._cleanup, "expired_deadline": self._expired_deadline,
                "protection": "windows_job" if os.name == "nt" else "posix_process_group"}

    def _check(self):
        with self._condition:
            deadlines = [d for d in (self.deadline, self._request_deadline, self._phase_deadline) if d is not None]
            if not self._closed and deadlines and time.monotonic() >= min(deadlines):
                self._timed_out = True
                self._expired_deadline = min(deadlines)
        if self._timed_out:
            # Watchdog owns bounded cleanup. Do not release a timeout until its
            # evidence distinguishes genuine exit from an unverified kill.
            self.close()
            raise GuardTimeout(self._evidence())
        if self._closed:
            raise GuardError("worker_closed", self._evidence())

    def _read_output(self):
        try:
            while True:
                raw = self.process.stdout.readline(MAX_MESSAGE_BYTES + 1)
                if not raw:
                    self._queue.put(("eof", None)); return
                if len(raw) > MAX_MESSAGE_BYTES or not raw.endswith(b"\n"):
                    self._queue.put(("error", "worker_protocol_error")); return
                self._queue.put(("message", json.loads(raw.decode("utf-8"))))
        except Exception:
            self._queue.put(("error", "worker_protocol_error"))

    def _write(self, value):
        self._check()
        raw = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8") + b"\n"
        if len(raw) > MAX_MESSAGE_BYTES:
            raise GuardError("control_message_too_large", self._evidence())
        try:
            self.process.stdin.write(raw)
            self.process.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            self._check()
            raise GuardError("worker_pipe_closed", self._evidence()) from None

    def _watch(self):
        while True:
            with self._condition:
                if self._closed:
                    return
                deadlines = [d for d in (self.deadline, self._request_deadline, self._phase_deadline) if d is not None]
                remaining = min(deadlines) - time.monotonic() if deadlines else None
                if remaining is None or remaining > 0:
                    self._condition.wait(timeout=remaining)
                    continue
                self._timed_out = True
                self._expired_deadline = min(deadlines)
            try:
                self.close()
            except GuardError:
                pass  # Request path reports the recorded cleanup failure.
            return

    def set_phase_deadline(self, deadline):
        """Set/clear an API phase cap; it cannot extend request or run deadlines."""
        with self._condition:
            self._phase_deadline = deadline
            self._condition.notify_all()

    def _receive(self):
        while True:
            self._check()
            try:
                kind, value = self._queue.get(timeout=0.025)
            except queue.Empty:
                continue
            self._check()  # Late messages never win against an expired deadline.
            if kind != "message":
                self.close()
                raise GuardError("worker_exited" if kind == "eof" else value, self._evidence())
            if not isinstance(value, dict):
                raise GuardError("worker_protocol_error", self._evidence())
            return value

    def start(self, timeout=5.0):
        if self.process is not None:
            raise GuardError("worker_already_started")
        self._started = time.monotonic()
        self._request_deadline = self._started + max(0, timeout)
        bootstrap = Path(__file__).with_name("process_guard_bootstrap.py")
        try:
            if os.name == "nt":
                self.job = _WindowsJob()
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            # Windows venv python.exe is a redirector that may create its real
            # interpreter before Job assignment. Start the actual interpreter.
            executable = getattr(sys, "_base_executable", None) or sys.executable
            command = [executable, "-I", "-S", "-u", str(bootstrap)]
            if self.windows_role:
                from evaluation_control.roles import worker_command, role_environment, runtime
                if os.name!="nt" or self.windows_role not in ("scoring","inference"):
                    raise GuardError("invalid_os_role")
                command, paths, identity = worker_command(self.windows_role)
                self.env, self.cwd = role_environment(), runtime()
            self.process = subprocess.Popen(command,
                cwd=self.cwd, env=self.env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, creationflags=flags, start_new_session=os.name != "nt", bufsize=0)
            self.pid = self.process.pid
            if self.job:
                self.job.assign(self.pid)  # Fail closed while child still waits at gate.
                self._assigned = True
            self._reader = threading.Thread(target=self._read_output, daemon=True, name="guard-pipe")
            self._watcher = threading.Thread(target=self._watch, daemon=True, name="guard-deadline")
            self._reader.start(); self._watcher.start()
            if self.windows_role:
                # Wrapper releases its lowbox child only after assignment to our kill-on-close Job.
                self.process.stdin.write(b"G"); self.process.stdin.flush()
            else:
                paths = [str(Path(p or os.getcwd()).resolve()) for p in sys.path]
                identity = {"executable": sys.executable, "prefix": sys.prefix, "exec_prefix": sys.exec_prefix}
            self._write({"protocol": "linktomap-process-guard-v1", "protected": True,
                         "target": self.target, "payload": self.payload, "sys_path": paths,
                         "runtime": identity})
            ready = self._receive()
            expected_pid = ready.get("pid") if self.windows_role and isinstance(ready,dict) else self.pid
            if type(expected_pid) is not int or expected_pid<=0 or ready != {"__guard_ready__": True, "pid": expected_pid}:
                raise GuardError("worker_bootstrap_failed")
            with self._condition:
                self._request_deadline = None
                self._condition.notify_all()
            return self
        except BaseException:
            self.close()
            if self._timed_out:
                raise GuardTimeout(self._evidence()) from None
            raise

    async def request(self, message, *, timeout, on_event=None):
        """One persistent-worker RPC; callback runs on this caller's event loop."""
        loop = asyncio.get_running_loop()
        async def callback(payload):
            if on_event is None:
                raise GuardError("worker_callback_missing")
            value = on_event(payload)
            return await value if inspect.isawaitable(value) else value
        try:
            return await asyncio.to_thread(self._request_sync, message, time.monotonic() + max(0, timeout), loop, callback)
        except asyncio.CancelledError:
            self.close()
            raise

    def _request_sync(self, message, deadline, loop, callback):
        if not self._request_lock.acquire(blocking=False):
            raise GuardError("concurrent_worker_request")
        try:
            self._check()
            with self._condition:
                self._request_deadline = deadline
                self._condition.notify_all()
            self._write({"__guard_request__": True, "value": message})
            while True:
                record = self._receive()
                if "__guard_result__" in record:
                    self._check()
                    return record["__guard_result__"]
                if "__guard_error__" in record:
                    raise GuardError("worker_exception", {**self._evidence(), "error_type": record.get("error_type")})
                is_call = "__guard_call__" in record
                if not is_call and "__guard_event__" not in record:
                    raise GuardError("worker_protocol_error", self._evidence())
                future = asyncio.run_coroutine_threadsafe(callback(record["value"] if is_call else record["__guard_event__"]), loop)
                with self._condition:
                    self._futures.add(future)
                try:
                    while True:
                        self._check()
                        try:
                            value = future.result(timeout=0.025)
                            break
                        except concurrent.futures.TimeoutError:
                            if future.done():
                                raise  # Callback raised TimeoutError; do not poll it forever.
                            continue
                    if is_call:
                        self._write({"__guard_reply__": record["__guard_call__"], "value": value})
                finally:
                    with self._condition:
                        self._futures.discard(future)
                    if not future.done():
                        future.cancel()
        except BaseException:
            self.close()
            if self._timed_out:
                raise GuardTimeout(self._evidence()) from None
            raise
        finally:
            with self._condition:
                self._request_deadline = None
                self._condition.notify_all()
            self._request_lock.release()

    def close(self, timeout=CLEANUP_SECONDS):
        """Terminate the whole owned tree, including descendants of an exited leader."""
        with self._close_lock:
            if self._cleanup is not None:
                if not self._cleanup["tree_terminated"]:
                    raise GuardError("worker_cleanup_unverified", self._evidence())
                return self._cleanup
            started = time.monotonic()
            end = started + min(CLEANUP_SECONDS, max(0.01, timeout))
            if self.cleanup_deadline is not None:
                end = min(end, self.cleanup_deadline)
            if self._expired_deadline is not None:
                end = min(end, self._expired_deadline + CLEANUP_SECONDS)
            with self._condition:
                self._closed = True
                for future in list(self._futures):
                    future.cancel()
                self._condition.notify_all()
            error = None
            active = 0 if self.process is None else None
            try:
                if self.process is not None:
                    if self.job and self._assigned:
                        self.job.terminate()
                    elif os.name != "nt":
                        try:
                            os.killpg(self.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    elif self.process.poll() is None:
                        self.process.kill()  # Assignment failed; gate was never released.
                    self.process.wait(timeout=max(0.001, end - time.monotonic()))
                    if self.job and self._assigned:
                        active = self.job.active()
                        while active and time.monotonic() < end:
                            time.sleep(min(0.01, max(0, end - time.monotonic())))
                            active = self.job.active()
                    elif os.name == "nt":
                        active = 0 if self.process.poll() is not None else None
                    else:
                        while time.monotonic() < end:
                            try:
                                os.killpg(self.pid, 0)
                            except ProcessLookupError:
                                active = 0
                                break
                            time.sleep(min(0.01, max(0, end - time.monotonic())))
            except Exception as exc:
                error = type(exc).__name__
            finally:
                if self.job:
                    self.job.close()  # Last owned handle kills members even if querying failed.
            exited = self.process is None or self.process.poll() is not None
            self._cleanup = {"leader_exited": exited, "exit_code": self.process.returncode if self.process else None,
                             "active_processes": active, "tree_terminated": exited and active == 0,
                             "cleanup_seconds": time.monotonic() - started, "error_type": error}
            # Pipes can be in use by a request thread; tree exit has already made
            # writes/reads unblock. Do not wait without a bound on Python locks.
            if self._reader and self._reader is not threading.current_thread():
                self._reader.join(timeout=max(0, end - time.monotonic()))
            if self.process:
                for pipe in (self.process.stdin, self.process.stdout):
                    try:
                        pipe.close()
                    except (OSError, ValueError):
                        pass
            self._cleanup["cleanup_seconds"] = time.monotonic() - started
            if not self._cleanup["tree_terminated"]:
                raise GuardError("worker_cleanup_unverified", self._evidence())
            return self._cleanup

    @property
    def cleanup(self):
        return self._cleanup

"""Persistent, pre-send reservation for the one authorized synthetic smoke bundle."""
from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


class LimitError(RuntimeError):
    def __init__(self, category="budget_exceeded"):
        self.category = category
        super().__init__(category)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class SmokeLedger:
    POST_LIMIT = 5
    INPUT_LIMIT = 20480
    OUTPUT_LIMIT = 4224
    COST_LIMIT = 0.10
    RUN_SECONDS = 180.0
    PURPOSE_LIMITS = {"probe": 1, "service_answer": 1, "replay_metadata": 3}

    def __init__(self, directory: Path, fixture_hash: str, *, wall=time.time, monotonic=time.monotonic):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "smoke_ledger.json"
        self.attempts_path = self.directory / "api_attempts.jsonl"
        self.wall, self.monotonic = wall, monotonic
        self.fixture_hash = fixture_hash
        self.deadline = None
        self._leased = False
        self.data = None

    @contextmanager
    def lease(self):
        """OS lease survives errors but releases on process exit; never erase a stale budget."""
        lock = (self.directory / "smoke_ledger.lock").open("a+b")
        try:
            if lock.tell() == 0:
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise LimitError("concurrent_run_blocked") from error
            self._leased = True
            if self.path.exists():
                self.data = json.loads(self.path.read_text(encoding="utf-8"))
                if self.data.get("fixture_manifest_sha256") != self.fixture_hash:
                    raise LimitError("ledger_fixture_mismatch")
            else:
                self.data = {"version": "synthetic_2a_limits_v1", "fixture_manifest_sha256": self.fixture_hash,
                             "started_at": utc_now(), "started_wall": self.wall(), "attempts": [],
                             "aborted": False, "finished": False}
                self._save()
            if self.wall() < self.data["started_wall"]:
                raise LimitError("clock_rollback")
            remaining = self.RUN_SECONDS - (self.wall() - self.data["started_wall"])
            self.deadline = self.monotonic() + max(0, remaining)
            if self.data["aborted"] or self.data["finished"]:
                raise LimitError("bundle_already_closed")
            self.remaining()
            yield self
        finally:
            if self._leased:
                lock.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(lock, fcntl.LOCK_UN)
            self._leased = False
            lock.close()

    def _save(self):
        temp = self.path.with_suffix(".tmp")
        with temp.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(self.data, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        # Sync clients can briefly hold a Windows sharing lock after a flush.
        # Retry the local rename only. A persistent error prevents dispatch.
        for attempt in range(4):
            try:
                os.replace(temp, self.path)
                return
            except PermissionError as exc:
                if getattr(exc, "winerror", None) not in (5, 32, 33) or attempt == 3:
                    raise
                time.sleep(0.025 * (attempt + 1))

    def remaining(self):
        if not self._leased or self.deadline is None:
            raise LimitError("ledger_lease_required")
        remaining = self.deadline - self.monotonic()
        if remaining <= 0:
            raise LimitError("timeout")
        return remaining

    def reserve(self, method, purpose, max_output, input_bound):
        self.remaining()
        attempts = self.data["attempts"]
        if self.data["aborted"] or self.data["finished"]:
            raise LimitError("bundle_already_closed")
        if method == "GET":
            if purpose != "model_probe" or any(x["method"] == "GET" for x in attempts):
                raise LimitError()
            reserved_in, reserved_out = 0, 0
        else:
            if method != "POST" or purpose not in self.PURPOSE_LIMITS:
                raise LimitError("unknown_purpose")
            if len([x for x in attempts if x["method"] == "POST"]) >= self.POST_LIMIT:
                raise LimitError()
            if sum(x["purpose"] == purpose for x in attempts) >= self.PURPOSE_LIMITS[purpose]:
                raise LimitError()
            cap = 128 if purpose == "probe" else 1024
            if not 0 < max_output <= cap or not 0 < input_bound <= 4096:
                raise LimitError()
            reserved_in, reserved_out = 4096, max_output
        # Input is reserved without discounts, plus the possible cache-write rate.
        reserve_usd = (reserved_in * (0.10 + 0.25) + reserved_out * 0.50) / 1000000
        if sum(x["reserved_input_tokens"] for x in attempts) + reserved_in > self.INPUT_LIMIT:
            raise LimitError()
        if sum(x["reserved_output_tokens"] for x in attempts) + reserved_out > self.OUTPUT_LIMIT:
            raise LimitError()
        if sum(x["reserved_cost_usd"] for x in attempts) + reserve_usd > self.COST_LIMIT:
            raise LimitError()
        attempt = {"attempt_index": len(attempts), "method": method, "purpose": purpose,
                   "status": "reserved_before_send", "retry_index": 0, "started_at": utc_now(),
                   "reserved_input_tokens": reserved_in, "reserved_output_tokens": reserved_out,
                   "input_upper_bound": input_bound, "reserved_cost_usd": reserve_usd,
                   "input_tokens": None, "output_tokens": None, "cached_input_tokens": None,
                   "reasoning_tokens": None, "cache_write_tokens": None}
        attempts.append(attempt)
        self._save()  # A failed or interrupted write prevents the request.
        return len(attempts) - 1

    def before_dispatch(self, index, record):
        """Persist the dispatch boundary before handing control to the transport."""
        self.remaining()
        self.data["attempts"][index].update(record, sent=True, status="dispatch_started")
        self._save()

    def record(self, index, record):
        self.data["attempts"][index].update(record)
        self._save()
        with self.attempts_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(self.data["attempts"][index], ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def close_bundle(self, *, failed=False):
        self.data["aborted"] = bool(failed)
        self.data["finished"] = not failed
        self.data["finished_at"] = utc_now()
        self._save()

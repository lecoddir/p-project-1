"""A top-level guard owns a delegated cgroup, including nested process groups."""
import importlib
import os
from pathlib import Path
import sys
import threading
import time
from uuid import uuid4

from evaluation.process_guard import GuardedProcess, GuardError
from .policy import require


def delegated_root():
    group = next(line[3:] for line in Path("/proc/self/cgroup").read_text().splitlines() if line.startswith("0::"))
    for mount in (Path("/sys/fs/cgroup"), Path("/sys/fs/cgroup/unified")):
        root = mount / group.lstrip("/")
        if (root / "cgroup.controllers").is_file() and os.access(root, os.W_OK):
            return root
    raise RuntimeError("delegated_cgroup_v2_required")


def enter(channel, payload):
    directory = Path(payload["group"])
    # A concurrent close first kills and waits for the gated bootstrap process.
    (directory / "cgroup.procs").write_text(str(os.getpid()), encoding="ascii")
    module, name = payload["target"].split(":")
    getattr(importlib.import_module(module), name)(channel, payload["payload"])


class LinuxJob(GuardedProcess):
    def __init__(self, *, target, bootstrap_payload=None, **kwargs):
        self.directory = delegated_root() / ("ltm-" + uuid4().hex)
        self.tree_lock = threading.RLock()
        super().__init__(target="release_service.linux_guard:enter",
                         bootstrap_payload=dict(group=str(self.directory), target=target, payload=bootstrap_payload or {}),
                         **kwargs)

    def start(self, timeout=5.0):
        self.directory.mkdir()
        try:
            require((self.directory / "cgroup.kill").exists(), "cgroup_kill_unavailable")
            return super().start(timeout)
        except BaseException:
            self.close()
            raise

    def close(self, timeout=10):
        with self.tree_lock:
            end = time.monotonic() + min(10, timeout)
            if self.cleanup_deadline is not None:
                end = min(end, self.cleanup_deadline)
            if self.directory.exists():
                (self.directory / "cgroup.kill").write_text("1")
            leader = super().close(timeout)
            if self.directory.exists():
                # A bootstrap racing the first kill is now either admitted or dead.
                (self.directory / "cgroup.kill").write_text("1")
                while "populated 1" in (self.directory / "cgroup.events").read_text():
                    if time.monotonic() >= end:
                        raise GuardError("linux_descendant_exit_unverified")
                    time.sleep(.01)
                self.directory.rmdir()
            return dict(leader, cgroup_empty=True)


def install():
    from app import service_graph
    from . import transport
    root = delegated_root()
    probe = root / ("ltm-check-" + uuid4().hex)
    probe.mkdir()
    try:
        (probe / "cgroup.kill").write_text("1")
        require("populated 0" in (probe / "cgroup.events").read_text(), "cgroup_not_empty")
    finally:
        probe.rmdir()
    service_graph.GuardedProcess = transport.GuardedProcess = LinuxJob

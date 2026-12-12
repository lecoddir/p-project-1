"""Trusted stdlib-only gate. Launched with Python -I -S before any worker import."""
import importlib
import json
import os
import sys

MAX_MESSAGE_BYTES = 16 * 1024 * 1024


class Channel:
    def __init__(self, incoming, outgoing):
        self.incoming, self.outgoing, self.sequence = incoming, outgoing, 0

    def _read(self):
        raw = self.incoming.readline(MAX_MESSAGE_BYTES + 1)
        if not raw:
            raise EOFError("controller closed")
        if len(raw) > MAX_MESSAGE_BYTES or not raw.endswith(b"\n"):
            raise ValueError("oversize control message")
        return json.loads(raw.decode("utf-8"))

    def _write(self, value):
        raw = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8") + b"\n"
        if len(raw) > MAX_MESSAGE_BYTES:
            raise ValueError("oversize worker message")
        self.outgoing.write(raw)
        self.outgoing.flush()

    def recv(self):
        value = self._read()
        if not isinstance(value, dict) or set(value) != {"__guard_request__", "value"}:
            raise ValueError("expected request")
        return value["value"]

    def send(self, value):
        self._write({"__guard_result__": value})

    def event(self, value):
        self._write({"__guard_event__": value})

    def call(self, value):
        """Blocking child-side RPC; parent callback may be asynchronous."""
        self.sequence += 1
        ident = self.sequence
        self._write({"__guard_call__": ident, "value": value})
        reply = self._read()
        if not isinstance(reply, dict) or reply.get("__guard_reply__") != ident:
            raise ValueError("RPC reply mismatch")
        if reply.get("error"):
            raise RuntimeError("controller RPC rejected")
        return reply["value"]


def main():
    channel = Channel(sys.stdin.buffer, sys.stdout.buffer)
    # There is deliberately no site initialization, project import, unpickling,
    # or target work above this read. Parent assigns the Job before releasing it.
    boot = channel._read()
    if boot.get("protocol") != "linktomap-process-guard-v1" or boot.get("protected") is not True:
        return 71
    sys.path[:] = boot["sys_path"]
    # Restore the caller's venv identity after the protected gate. Nested guards
    # still launch _base_executable directly; ordinary child processes inherit
    # this Job even if their venv executable is itself a redirector.
    sys.executable = boot["runtime"]["executable"]
    sys.prefix = boot["runtime"]["prefix"]
    sys.exec_prefix = boot["runtime"]["exec_prefix"]
    # Worker prints cannot corrupt the control pipe. Diagnostics use stderr.
    sys.stdout = sys.stderr
    channel._write({"__guard_ready__": True, "pid": os.getpid()})
    module, separator, name = boot["target"].partition(":")
    if not separator or not module or not name:
        return 71
    try:
        target = importlib.import_module(module)
        for part in name.split("."):
            target = getattr(target, part)
        target(channel, boot["payload"])
        return 0
    except EOFError:
        return 0
    except BaseException as error:
        # Neither traceback nor exception message can expose input/key material.
        channel._write({"__guard_error__": "worker_exception", "error_type": type(error).__name__})
        return 70


if __name__ == "__main__":
    raise SystemExit(main())

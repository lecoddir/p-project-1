"""A kernel-owned local lock is released even when the server exits unexpectedly."""
import os
from contextlib import contextmanager


@contextmanager
def exclusive(path):
    lock = path.with_name(path.name + ".instance.lock")
    with lock.open("a+b") as f:
        if f.tell() == 0:
            f.write(b"1")
            f.flush()
        f.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield

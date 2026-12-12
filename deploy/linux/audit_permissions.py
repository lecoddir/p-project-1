"""Read-only operator check before enabling the system unit. Prints no secret values."""
import os
from pathlib import Path
import stat
import sys

def check(path,allowed,owner=0):
    p=Path(path)
    info=p.lstat()
    if p.resolve(strict=True)!=p or info.st_uid!=owner or stat.S_IMODE(info.st_mode) & ~allowed:
        raise SystemExit("Unexpected owner, mode or path: "+str(p))

if __name__=="__main__":
    check("/etc/linktomap/service.env",0o600)
    check("/etc/linktomap",0o750)
    check(os.environ["LTM_TLS_KEY"],0o600)
    check("/opt/linktomap",0o755)
    print("Operator-owned config, code root and TLS key permissions verified.")

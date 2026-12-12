"""Local operator CLI. No passwords in arguments; only marked account databases accepted."""
import argparse
from getpass import getpass
from pathlib import Path
import sqlite3
from contextlib import closing
from .storage import data_path, MARKER

def main():
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("action",choices=("disable","reset","stop-ai","resume-ai"))
    p.add_argument("--username")
    args=p.parse_args()
    base=data_path(args.directory)
    if (base/".release-id").read_text("ascii") not in (MARKER+"/synthetic",MARKER+"/service"):
        p.error("unrecognized release database")
    if args.action=="resume-ai" and (base/".restore-hold").exists():
        p.error("restored ledger requires operator reconciliation")
    import os
    os.environ.update(DATA_DIR=str(base),LINKTOMAP_MODE="evaluation",PYTHON_DOTENV_DISABLED="1")
    from .accounts import administer
    with closing(sqlite3.connect((base/"app.db").as_uri()+"?mode=rw",uri=True)) as c, c:
        c.execute("PRAGMA foreign_keys=ON")
        if args.action in ("disable","reset"):
            if not args.username:p.error("--username required")
            password=getpass("New password: ") if args.action=="reset" else None
            if password is not None and password!=getpass("Confirm: "): p.error("password confirmation mismatch")
            administer(c,args.username,args.action,password)
        else:
            c.execute("UPDATE service_limits SET stopped=?",(args.action=="stop-ai",))

if __name__=="__main__": main()

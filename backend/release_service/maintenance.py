"""Offline SQLite snapshots. No live HTTP or provider operations."""
import argparse
from contextlib import contextmanager
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
import time

from .instance import exclusive
from .policy import ROOT, require
from .storage import MARKER, check_recovery, data_path
from .volume import base_directory


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def marker():
    mode = os.environ["LTM_VOLUME_MODE"]
    require(mode in ("service", "synthetic"), "invalid_storage_mode")
    return MARKER + "/" + mode


def validate_db(conn):
    require(conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
            and not conn.execute("PRAGMA foreign_key_check").fetchall()
            and conn.execute("PRAGMA user_version").fetchone() == (802,), "invalid_snapshot_database")
    check_recovery(conn)
    require(not conn.execute("SELECT 1 FROM cost_jobs WHERE status='active' LIMIT 1").fetchone(),
            "active_job_recover_before_backup")
    require(not conn.execute("SELECT 1 FROM service_graph_jobs LIMIT 1").fetchone(),"unfinished_graph_job")
    files = {}
    for name, size in conn.execute("SELECT stored_name,size FROM files"):
        require(re.fullmatch(r"[a-f0-9]{32}\.(?:pdf|docx)", name) and name not in files, "invalid_upload_reference")
        files[name] = size
    return files


def private_parent(path):
    root = Path(os.environ["LTM_BACKUP_ROOT"])
    volume = base_directory()
    require(root == root.resolve(strict=True) and root.is_absolute() and root.is_dir()
            and not root.is_relative_to(ROOT) and not root.is_relative_to(volume) and not volume.is_relative_to(root)
            and root.stat().st_uid == os.getuid() and root.stat().st_mode & 0o077 == 0, "unsafe_backup_root")
    require(path == path.resolve() and path.parent == root, "foreign_backup_path")


def regular(path):
    require(path == path.resolve(strict=True) and path.is_file() and path.stat().st_nlink == 1, "unsafe_snapshot_member")
    return path


@contextmanager
def offline_source(source):
    with exclusive(source):
        db=regular(source/"app.db")
        with closing(sqlite3.connect(db.as_uri()+"?mode=rw",uri=True,timeout=2)) as barrier:
            # A second read connection feeds SQLite's backup API. The reserved writer
            # also serializes offline account administration, without changing any row.
            barrier.execute("BEGIN IMMEDIATE")
            yield


def backup(source, destination):
    private_parent(destination)
    source = data_path(source)
    require(regular(source/".release-id").read_text("ascii") == marker(), "foreign_snapshot_mode")
    started = time.monotonic()
    with offline_source(source), exclusive(destination):
        require(not destination.exists(), "backup_destination_exists")
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            stage = Path(tmp)/"snapshot"
            stage.mkdir(mode=0o700)
            database = regular(source/"app.db")
            with closing(sqlite3.connect(database.as_uri()+"?mode=ro",uri=True)) as src, closing(sqlite3.connect(stage/"app.db")) as dst:
                src.backup(dst)
                dst.execute("PRAGMA journal_mode=DELETE")
                refs = validate_db(dst)
            shutil.copyfile(source/".release-id",stage/".release-id")
            (stage/"uploads").mkdir(mode=0o700)
            for name, size in refs.items():
                upload = regular(source/"uploads"/name)
                require(upload.stat().st_size == size,"attachment_size_mismatch")
                shutil.copyfile(upload,stage/"uploads"/name)
                require(sha(upload)==sha(stage/"uploads"/name),"attachment_copy_mismatch")
            inventory = {p.relative_to(stage).as_posix():sha(p) for p in stage.rglob("*") if p.is_file()}
            (stage/"inventory.json").write_text(json.dumps(inventory,sort_keys=True))
            for member in stage.rglob("*"):
                if member.is_file():member.chmod(0o600)
            stage.rename(destination)
    return {"files":len(inventory),"bytes":sum((destination/n).stat().st_size for n in inventory),
            "inventory_sha256":sha(destination/"inventory.json"),"seconds":round(time.monotonic()-started,3)}


def restore(snapshot, destination, expected):
    started = time.monotonic()
    private_parent(snapshot)
    destination = data_path(destination)
    with exclusive(destination):
        require(not destination.exists(), "restore_requires_new_directory")
        manifest = regular(snapshot/"inventory.json")
        require(sha(manifest)==expected,"backup_inventory_untrusted")
        inventory = json.loads(manifest.read_bytes())
        require({".release-id","app.db"} <= inventory.keys(), "missing_snapshot_database")
        require(regular(snapshot/".release-id").read_text("ascii")==marker(),"foreign_snapshot_mode")
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            stage=Path(tmp)/"restored"
            stage.mkdir(mode=0o700)
            (stage/"uploads").mkdir(mode=0o700)
            for name, digest in inventory.items():
                require(name in (".release-id","app.db") or re.fullmatch(r"uploads/[a-f0-9]{32}\.(pdf|docx)",name),
                        "unsupported_snapshot_member")
                shutil.copyfile(regular(snapshot/name),stage/name)
                require(sha(stage/name)==digest,"snapshot_hash_mismatch")
            with closing(sqlite3.connect(stage/"app.db")) as conn, conn:
                refs=validate_db(conn)
                require(set(inventory)=={".release-id","app.db"}|{"uploads/"+n for n in refs}, "attachment_index_mismatch")
                require(all((stage/"uploads"/n).stat().st_size==s for n,s in refs.items()), "attachment_size_mismatch")
                conn.execute("UPDATE auth_sessions SET revoked=1")
                conn.execute("UPDATE service_limits SET stopped=1")
            (stage/".restore-hold").write_text(expected+"\n",encoding="ascii")
            for member in stage.rglob("*"):
                if member.is_file():member.chmod(0o600)
            stage.rename(destination)
    return {"files_verified":len(inventory),"revoked_all_sessions":True,"cost_reconciliation_required":True,
            "seconds":round(time.monotonic()-started,3)}


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser()
    actions=p.add_subparsers(dest="action",required=True)
    for name in ("provision","backup","restore"):
        sub=actions.add_parser(name)
        sub.add_argument("store",type=Path)
        if name!="provision":sub.add_argument("snapshot",type=Path)
        if name=="restore":sub.add_argument("--inventory-sha256",required=True)
    args=p.parse_args()
    base_directory()
    store=data_path(args.store)
    if args.action=="provision":
        fake=os.environ["LTM_VOLUME_MODE"]=="synthetic"
        from . import policy, storage
        os.environ["DATA_DIR"]=str(store)
        policy.safe_environment(fake)
        with exclusive(store):
            require(not store.exists(),"provision_requires_new_directory")
            storage.initialize(store,fake)
        outcome={"provisioned":True}
    elif args.action=="backup":outcome=backup(store,args.snapshot)
    else:outcome=restore(args.snapshot,store,args.inventory_sha256)
    print(json.dumps(outcome))


if __name__=="__main__":
    main()

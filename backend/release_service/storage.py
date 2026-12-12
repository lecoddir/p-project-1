import json
from pathlib import Path
import sqlite3

from .policy import ENGINE, ROOT, VERSION, PolicyError, checkpoint, require

MARKER = "LinkToMap/8B2/accounts-v1/GASP-Full/2.1.0"


def data_path(path):
    base = ROOT.parents[1] / "service_data" / "8b3"
    import os
    if os.environ.get("LTM_VOLUME"):
        from .volume import base_directory
        base = base_directory()
    p = Path(path).absolute()
    require(p == p.resolve(), "redirected_data_path")
    require(base.resolve() == base and p.parent == base and p.name not in ("", ".", ".."), "foreign_data_root")
    for name in ("app.db", "uploads", ".release-id", "app.db-wal", "app.db-shm"):
        require((p/name).resolve() == p/name, "redirected_release_storage")
    for other in (p.with_name(p.name + ".instance.lock"), p / ".restore-hold"):
        require(other.resolve() == other, "redirected_release_control")
    return p


def stored_checkpoint(raw, sid, seq):
    try:
        value = json.loads(raw)
        require(isinstance(value, dict), "missing_checkpoint_object")
        checkpoint(value, sid, f"T{seq:02d}")
    except (TypeError, ValueError, KeyError) as exc:
        raise PolicyError("invalid_stored_checkpoint") from exc


def inspect_session(conn, sid):
    row = conn.execute("SELECT engine_id FROM sessions WHERE id=?", (sid,)).fetchone()
    if row is None:
        return
    require(row[0] == ENGINE, "foreign_session_engine")
    for engine, raw, seq in conn.execute("""SELECT g.engine_id,g.checkpoint,n.seq
            FROM service_graph_records g JOIN nodes n ON n.id=g.node_id WHERE n.session_id=?""", (sid,)):
        require(engine == ENGINE, "foreign_record_engine")
        if raw is not None:
            stored_checkpoint(raw, sid, seq)


def check_recovery(conn):
    from .policy import require
    invalid=conn.execute("""SELECT 1 FROM service_graph_jobs g WHERE NOT EXISTS
        (SELECT 1 FROM cost_jobs j JOIN sessions s ON s.id=j.sid AND s.user_id=j.owner
         WHERE j.status='active' AND j.graph_token=g.token AND j.sid=g.session_id AND j.nid=g.node_id)""").fetchone()
    require(not invalid,"unowned_recovery_job")
    for (sid,) in conn.execute("SELECT id FROM sessions"):
        inspect_session(conn, sid)
    for sid, nid, undo, seq, node_sid in conn.execute("""SELECT j.session_id,j.node_id,j.undo,n.seq,n.session_id
            FROM service_graph_jobs j LEFT JOIN nodes n ON n.id=j.node_id"""):
        require(node_sid == sid, "foreign_recovery_job")
        saved = json.loads(undo)
        require(isinstance(saved,dict) and "fields" in saved and "baseline_cache" not in saved,
                "incompatible_undo")
        rec = saved.get("record")
        if rec:
            require(rec["node_id"] == nid and rec["engine_id"] == ENGINE, "foreign_undo")
            if rec.get("checkpoint") is not None:
                stored_checkpoint(rec["checkpoint"], sid, seq)
        require(all(e["session_id"] == sid and e["target_id"] == nid for e in saved["edges"]),
                "foreign_recovery_edges")


def initialize(path, fake):
    from app import db
    from . import accounts, budget
    expected_marker = MARKER + ("/synthetic" if fake else "/service")
    marker = path / ".release-id"
    if marker.exists():
        require(marker.read_text("ascii") == expected_marker, "unrecognized_release_directory")
        require((path/"app.db").is_file(), "release_database_missing")
        uri = (path/"app.db").as_uri() + "?mode=ro"
        with sqlite3.connect(uri, uri=True) as conn:
            require(conn.execute("PRAGMA user_version").fetchone()[0] == 802 and not conn.execute("PRAGMA foreign_key_check").fetchone(), "invalid_owner_schema")
            check_recovery(conn)
    else:
        require(not path.exists() or not any(path.iterdir()), "unmarked_nonempty_directory")
        path.mkdir(parents=True, exist_ok=True)
        # Only a new release database reaches here. Preserve historical tables and migrations.
        with sqlite3.connect(path/"app.db") as fresh:
            fresh.executescript(accounts.SCHEMA)
            fresh.execute("PRAGMA user_version=802")
            fresh.execute("""CREATE TABLE sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL REFERENCES users(id), title TEXT NOT NULL,
                center_x REAL NOT NULL DEFAULT 0, center_y REAL NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                engine_id TEXT NOT NULL DEFAULT 'gasp_v1' CHECK(engine_id='gasp_v1'))""")
            fresh.executescript(budget.SCHEMA)
            fresh.executescript("""
              CREATE INDEX sessions_owner ON sessions(user_id,updated_at);
              CREATE TRIGGER immutable_owner BEFORE UPDATE OF id,user_id ON sessions
                BEGIN SELECT RAISE(ABORT,'immutable_owner'); END;
            """)
    db.init()
    with db.connect() as conn:
        for table in ("sessions", "service_graph_records"):
            for op in ("INSERT", "UPDATE"):
                conn.execute(f"""CREATE TRIGGER IF NOT EXISTS release_{table}_{op}
                    BEFORE {op} ON {table} WHEN NEW.engine_id IS NOT 'gasp_v1'
                    BEGIN SELECT RAISE(ABORT,'release_engine_required'); END""")
        guards(conn)
        check_recovery(conn)
    if not marker.exists():
        with marker.open("x", encoding="ascii") as out:
            out.write(expected_marker)
    db.recover_interrupted()
    with budget.transaction() as c:
        budget.recover(c)
    from .ownership import reconcile_files
    reconcile_files()

def guards(c):
    c.execute("""CREATE TRIGGER IF NOT EXISTS admitted_node BEFORE INSERT ON nodes
        WHEN NOT EXISTS (SELECT 1 FROM cost_jobs j JOIN sessions s ON s.id=j.sid AND s.user_id=j.owner
        JOIN users u ON u.id=j.owner AND u.active=1 JOIN auth_sessions a ON a.fingerprint=j.auth_fp AND a.user_id=u.id
        WHERE j.status='active' AND j.kind IN ('ask','import') AND j.sid=NEW.session_id
        AND a.revoked=0 AND a.expires>unixepoch())
        BEGIN SELECT RAISE(ABORT,'unowned_new_node'); END""")
    c.execute("""CREATE TRIGGER IF NOT EXISTS answer_handoff BEFORE UPDATE OF state ON nodes
        WHEN OLD.state='answering' AND NEW.state='analyzing' AND NOT EXISTS
        (SELECT 1 FROM cost_jobs j JOIN auth_sessions a ON a.fingerprint=j.auth_fp
         JOIN users u ON u.id=j.owner AND a.user_id=u.id AND u.active=1
         JOIN sessions s ON s.user_id=u.id AND s.id=j.sid
         WHERE j.nid=NEW.id AND s.id=NEW.session_id AND j.status='active'
           AND a.revoked=0 AND a.expires>unixepoch())
        BEGIN SELECT RAISE(ABORT,'unauthorized_answer_handoff'); END""")
    for table in ("nodes","edges","files"):
        c.execute(f"""CREATE TRIGGER IF NOT EXISTS immutable_{table} BEFORE UPDATE OF session_id,id ON {table}
                   WHEN NEW.session_id != OLD.session_id OR NEW.id != OLD.id
                   BEGIN SELECT RAISE(ABORT,'immutable_membership'); END""")
    for action in ("INSERT","UPDATE"):
        for table,predicate in (
            ("nodes","NEW.quote_node_id IS NOT NULL AND NOT EXISTS(SELECT 1 FROM nodes WHERE id=NEW.quote_node_id AND session_id=NEW.session_id)"),
            ("edges","NOT EXISTS(SELECT 1 FROM nodes WHERE id=NEW.target_id AND session_id=NEW.session_id) OR (NEW.source_id IS NOT NULL AND NOT EXISTS(SELECT 1 FROM nodes WHERE id=NEW.source_id AND session_id=NEW.session_id))"),
            ("file_links","NOT EXISTS(SELECT 1 FROM files f JOIN nodes n ON n.session_id=f.session_id WHERE f.id=NEW.file_id AND n.id=NEW.node_id)"),
            ("service_graph_jobs","NOT EXISTS(SELECT 1 FROM cost_jobs j JOIN sessions s ON s.user_id=j.owner AND s.id=j.sid WHERE j.status='active' AND j.sid=NEW.session_id AND j.nid=NEW.node_id AND j.graph_token=NEW.token)")):
            c.execute(f"""CREATE TRIGGER IF NOT EXISTS scope_{table}_{action} BEFORE {action} ON {table}
                          WHEN {predicate} BEGIN SELECT RAISE(ABORT,'invalid_owner_or_membership'); END""")

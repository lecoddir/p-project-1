"""SQLite 저장소: 대화 세션, 문답 노드, 연결선, 자료 파일."""
import json
import sqlite3
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    center_x REAL NOT NULL DEFAULT 0,
    center_y REAL NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS nodes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    ai_link TEXT NOT NULL DEFAULT '',
    quote_node_id INTEGER,
    quote_text TEXT,
    quote_start INTEGER,
    quote_end INTEGER,
    state TEXT NOT NULL DEFAULT 'answering',
    error TEXT,
    judge_ms REAL,
    judge_detail TEXT,
    q_emb BLOB,
    a_emb BLOB,
    emb_model TEXT,
    pos_x REAL,
    pos_y REAL,
    created_at TEXT NOT NULL,
    UNIQUE (session_id, seq)
);
CREATE TABLE IF NOT EXISTS edges (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    source_id INTEGER REFERENCES nodes(id) ON DELETE CASCADE,
    target_id INTEGER NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    relation TEXT NOT NULL,
    origin TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'ok',
    confidence REAL,
    evidence TEXT,
    evidence_start INTEGER,
    evidence_end INTEGER,
    locked INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    filename TEXT NOT NULL,
    stored_name TEXT NOT NULL,
    mime TEXT,
    size INTEGER NOT NULL DEFAULT 0,
    pos_x REAL,
    pos_y REAL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS file_links (
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    node_id INTEGER NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    PRIMARY KEY (file_id, node_id)
);
CREATE INDEX IF NOT EXISTS idx_nodes_session ON nodes(session_id, seq);
CREATE INDEX IF NOT EXISTS idx_edges_session ON edges(session_id);
CREATE INDEX IF NOT EXISTS idx_edges_target ON edges(target_id);
CREATE TABLE IF NOT EXISTS service_graph_records (
    node_id INTEGER PRIMARY KEY REFERENCES nodes(id) ON DELETE CASCADE,
    engine_id TEXT NOT NULL, conditions TEXT NOT NULL, checkpoint TEXT, extraction TEXT NOT NULL, search_block TEXT
);
CREATE TABLE IF NOT EXISTS service_graph_jobs (
    session_id INTEGER PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
    node_id INTEGER NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    token TEXT NOT NULL UNIQUE, undo TEXT NOT NULL, applied INTEGER NOT NULL DEFAULT 0
);
"""

NODE_COLUMNS = {
    "question", "answer", "title", "summary", "ai_link", "quote_node_id", "quote_text", "quote_start", "quote_end",
    "state", "error", "judge_ms", "judge_detail", "q_emb", "a_emb", "emb_model", "pos_x", "pos_y", "graph_status", "graph_work_due",
}
NODE_PUBLIC = (
    "id", "session_id", "seq", "question", "answer", "title", "summary", "quote_node_id", "quote_text",
    "quote_start", "quote_end", "state", "error", "judge_ms", "judge_detail", "pos_x", "pos_y", "created_at", "graph_status",
)
# 예전 버전 DB에 없던 컬럼은 시작할 때 추가한다
MIGRATIONS = {"nodes": {"summary": "TEXT NOT NULL DEFAULT ''", "ai_link": "TEXT NOT NULL DEFAULT ''",
                        "graph_status": "TEXT","graph_work_due": "INTEGER NOT NULL DEFAULT 0"},
              "sessions": {"engine_id": "TEXT NOT NULL DEFAULT 'baseline_openai_replay'"},
              "service_graph_records": {"search_block": "TEXT"}}
EDGE_COLUMNS = {
    "source_id", "relation", "origin", "status", "confidence", "evidence",
    "evidence_start", "evidence_end", "locked",
}
FILE_PUBLIC = ("id", "session_id", "filename", "mime", "size", "pos_x", "pos_y", "created_at")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


_graph_edit_connection = ContextVar("graph_edit_connection", default=None)


@contextmanager
def connect():
    existing = _graph_edit_connection.get()
    if existing is not None:
        yield existing
        return
    conn = sqlite3.connect(config.DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


@contextmanager
def manual_graph_edit():
    """Serialize edge lookup, validation and mutation with the automated writer.

    This scope contains only synchronous DB calls in the editing request.
    Their connect() calls share the owner's transaction and never commit it.
    """
    with connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        binding = _graph_edit_connection.set(conn)
        try:
            yield
        finally:
            _graph_edit_connection.reset(binding)


def init() -> None:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    with connect() as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(SCHEMA)
        for table, columns in MIGRATIONS.items():
            existing = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
            for name, decl in columns.items():
                if name not in existing:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")
                    if table=="nodes" and name=="graph_status":
                        # Derive display status only from decisions already stored in a pre-3-B database.
                        conn.execute("""UPDATE nodes SET graph_status=CASE
                            WHEN EXISTS(SELECT 1 FROM edges e WHERE e.target_id=nodes.id AND e.locked=1) THEN 'manual'
                            WHEN EXISTS(SELECT 1 FROM edges e WHERE e.target_id=nodes.id) THEN 'resolved'
                            WHEN json_valid(judge_detail) THEN CASE
                                WHEN json_array_length(judge_detail,'$.graph_engine.diagnostics.validation_issues')>0 THEN 'error'
                                WHEN json_extract(judge_detail,'$.graph_engine.status') IN ('pending','error')
                                THEN json_extract(judge_detail,'$.graph_engine.status') END END
                            WHERE state='done' AND graph_status IS NULL""")


def _set_clause(fields: dict, allowed: set) -> str:
    unknown = set(fields) - allowed
    if unknown:
        raise ValueError(f"알 수 없는 컬럼: {unknown}")
    return ", ".join(f"{k} = ?" for k in fields)


# ── 세션 ──

def list_sessions() -> list[dict]:
    with connect() as c:
        rows = c.execute(
            """SELECT s.*, (SELECT COUNT(*) FROM nodes n WHERE n.session_id = s.id) AS node_count
               FROM sessions s ORDER BY s.updated_at DESC, s.id DESC"""
        ).fetchall()
    return [dict(r) for r in rows]


def create_session(title: str, engine_id: str | None = None) -> dict:
    ts = now()
    with connect() as c:
        sid = c.execute(
            "INSERT INTO sessions (title, created_at, updated_at,engine_id) VALUES (?, ?, ?, ?)",
            (title, ts, ts, engine_id or config.GRAPH_ENGINE)
        ).lastrowid
    return get_session(sid)


def get_session(sid: int) -> dict | None:
    with connect() as c:
        row = c.execute("SELECT * FROM sessions WHERE id = ?", (sid,)).fetchone()
    return dict(row) if row else None


def update_session(sid: int, **fields) -> None:
    fields["updated_at"] = now()
    cols = _set_clause(fields, {"title", "center_x", "center_y", "updated_at"})
    with connect() as c:
        c.execute(f"UPDATE sessions SET {cols} WHERE id = ?", (*fields.values(), sid))


def touch_session(sid: int) -> None:
    update_session(sid)


def delete_session(sid: int) -> list[str]:
    """세션을 지우고, 디스크에서 지워야 할 업로드 파일 이름을 돌려준다."""
    with connect() as c:
        names = [r["stored_name"] for r in c.execute("SELECT stored_name FROM files WHERE session_id = ?", (sid,))]
        c.execute("DELETE FROM sessions WHERE id = ?", (sid,))
    return names


def session_state(sid: int) -> dict | None:
    with connect() as c:
        if not c.in_transaction:
            c.execute("BEGIN")
        row = c.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone()
        if not row:
            return None
        session = dict(row)
        nodes = [node_public(r) for r in c.execute("SELECT * FROM nodes WHERE session_id = ? ORDER BY seq", (sid,))]
        edges = [dict(r) for r in c.execute("SELECT * FROM edges WHERE session_id = ? ORDER BY id", (sid,))]
        files = [file_public(r) for r in c.execute("SELECT * FROM files WHERE session_id = ? ORDER BY id", (sid,))]
        links = [
            dict(r)
            for r in c.execute(
                """SELECT fl.file_id, fl.node_id FROM file_links fl
                   JOIN files f ON f.id = fl.file_id WHERE f.session_id = ?""",
                (sid,),
            )
        ]
    return {"session": session, "nodes": nodes, "edges": edges, "files": files, "file_links": links}


# ── 문답 노드 ──

def node_public(row) -> dict:
    d = {k: row[k] for k in NODE_PUBLIC}
    d["judge_detail"] = json.loads(d["judge_detail"]) if d["judge_detail"] else None
    return d


class SessionBusy(ValueError):
    pass


def create_node(sid: int, question: str, quote: dict | None = None, answer: str = "",
                state: str = "answering", title: str = "", summary: str = "", sequential: bool = False) -> dict:
    q = quote or {}
    with connect() as c:
        if sequential:
            c.execute("BEGIN IMMEDIATE")
            if (c.execute("SELECT 1 FROM service_graph_jobs WHERE session_id=?", (sid,)).fetchone() or
                c.execute("SELECT 1 FROM nodes WHERE session_id=? AND (state IN ('answering','analyzing') OR graph_work_due=1)", (sid,)).fetchone()):
                raise SessionBusy("이 대화의 이전 문답을 처리하고 있어요.")
        nid = c.execute(
            """INSERT INTO nodes (session_id, seq, question, answer, title, summary, quote_node_id, quote_text,
                                  quote_start, quote_end, state, created_at)
               VALUES (?, (SELECT COALESCE(MAX(seq), 0) + 1 FROM nodes WHERE session_id = ?),
                       ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (sid, sid, question, answer, title, summary, q.get("node_id"), q.get("text"), q.get("start"),
             q.get("end"), state, now()),
        ).lastrowid
        if sequential:
            c.execute("UPDATE nodes SET graph_work_due=1 WHERE id=?", (nid,))
    touch_session(sid)
    return get_node(nid)


def get_node(nid: int, with_emb: bool = False) -> dict | None:
    with connect() as c:
        row = c.execute("SELECT * FROM nodes WHERE id = ?", (nid,)).fetchone()
    if not row:
        return None
    return dict(row) if with_emb else node_public(row)


def update_node(nid: int, *, connection: sqlite3.Connection | None = None, **fields) -> None:
    if not fields:
        return
    detail = fields.get("judge_detail")
    if detail is not None and not isinstance(detail, str):
        fields["judge_detail"] = json.dumps(detail, ensure_ascii=False)
    cols = _set_clause(fields, NODE_COLUMNS)
    if connection is not None:
        connection.execute(f"UPDATE nodes SET {cols} WHERE id = ?", (*fields.values(), nid))
        return
    with connect() as c:
        c.execute(f"UPDATE nodes SET {cols} WHERE id = ?", (*fields.values(), nid))


def finish_locked_analysis(nid: int, *, connection: sqlite3.Connection | None = None) -> bool:
    """Finish only processing state when a manual incoming edge takes priority."""
    if connection is None:
        connection = _graph_edit_connection.get()
    if connection is None:
        with connect() as c:
            c.execute("BEGIN IMMEDIATE")
            return finish_locked_analysis(nid, connection=c)
    locked = connection.execute(
        "SELECT 1 FROM edges WHERE target_id = ? AND locked = 1", (nid,)
    ).fetchone() is not None
    if locked:
        connection.execute(
            "UPDATE nodes SET state = 'done', error = NULL WHERE id = ? AND state = 'analyzing' AND answer != ''",
            (nid,),
        )
        connection.execute("UPDATE nodes SET graph_status='manual' WHERE id=? AND state='done'",(nid,))
    return locked


def begin_analysis(nid: int) -> str:
    """Check answer/lock and enter analyzing in one transaction."""
    with connect() as c:
        c.execute("BEGIN IMMEDIATE")
        node = c.execute("SELECT answer,state,session_id FROM nodes WHERE id = ?", (nid,)).fetchone()
        if node is None:
            return "missing"
        if not node["answer"] or node["state"] in ("answering", "error"):
            return "empty"
        if finish_locked_analysis(nid, connection=c):
            return "locked"
        if (c.execute("""SELECT 1 FROM nodes WHERE session_id=? AND
                (state IN ('answering','analyzing') OR graph_work_due=1)""",(node["session_id"],)).fetchone()
                or c.execute("SELECT 1 FROM service_graph_jobs WHERE session_id=?", (node["session_id"],)).fetchone()):
            return "busy"
        c.execute("UPDATE nodes SET state='analyzing',error=NULL,graph_work_due=1 WHERE id=?", (nid,))
    return "started"


def update_unlocked_node(nid: int, **fields) -> bool:
    """Post-analysis metadata must not write past a newly confirmed manual edge."""
    with connect() as c:
        c.execute("BEGIN IMMEDIATE")
        if finish_locked_analysis(nid, connection=c):
            return False
        update_node(nid, connection=c, **fields)
    return True


def nodes_for_judge(sid: int, before_seq: int) -> list[dict]:
    """판단 후보: 이 문답보다 앞서고 답변이 있는 문답들 (임베딩 포함, 순번 순)."""
    with connect() as c:
        rows = c.execute(
            """SELECT * FROM nodes WHERE session_id = ? AND seq < ? AND answer != ''
               AND state IN ('done', 'analyzing') ORDER BY seq""",
            (sid, before_seq),
        ).fetchall()
    return [dict(r) for r in rows]


def history_for_answer(sid: int, before_seq: int, budget: int) -> list[dict]:
    """답변 모델에 함께 보낼 이전 문답. 최근 것부터 글자 수 예산만큼 담는다.

    지금 지도에 있는 주 연결(부모 순번·관계)도 함께 돌려준다. 0 = 중심(새 주제).
    """
    with connect() as c:
        rows = c.execute(
            """SELECT n.seq, n.question, n.quote_text, n.answer, n.title, n.summary,
                      CASE WHEN e.id IS NULL THEN NULL ELSE COALESCE(p.seq, 0) END AS parent_seq,
                      e.relation AS relation
               FROM nodes n
               LEFT JOIN edges e ON e.target_id = n.id AND e.kind = 'primary'
               LEFT JOIN nodes p ON p.id = e.source_id
               WHERE n.session_id = ? AND n.seq < ? AND n.answer != '' AND n.state IN ('done', 'analyzing')
               ORDER BY n.seq DESC""",
            (sid, before_seq),
        ).fetchall()
    picked = []
    for r in rows:
        size = len(r["question"]) + len(r["answer"]) + len(r["quote_text"] or "")
        if picked and size > budget:
            break
        picked.append(dict(r))
        budget -= size
    return list(reversed(picked))


def recover_interrupted() -> list[int]:
    """서버가 꺼지면서 멈춘 문답을 정리한다.

    완성된 답변과 수동 연결은 보존하고, 중단된 요청을 자동으로 재실행하지 않는다.
    """
    with connect() as c:
        c.execute("BEGIN IMMEDIATE")
        c.execute(
            "UPDATE nodes SET state = 'error', error = ? WHERE state = 'answering'",
            ("서버가 다시 시작되어 답변이 중단됐어요. 다시 물어봐 주세요.",),
        )
        # A user-confirmed graph already exists. Recovery only finishes state;
        # it must not schedule inference or replace any source/edge/position.
        c.execute("""UPDATE nodes SET state = 'done', graph_status='manual', error = NULL
                     WHERE state = 'analyzing' AND answer != ''
                     AND EXISTS (SELECT 1 FROM edges e WHERE e.target_id = nodes.id AND e.locked = 1)""")
        from .service_store import recover_jobs
        recover_jobs(c)
        c.execute("UPDATE nodes SET graph_work_due=0 WHERE graph_work_due=1")
        c.execute("""UPDATE nodes SET state='done',graph_status='error',error='서버 재시작으로 관계 분석이 중단됐어요.'
            WHERE state='analyzing' AND answer!=''""")
        c.execute("""UPDATE nodes SET state='error',error='완성된 답변이 없어요.'
            WHERE state='analyzing' AND answer=''""")
        return []


def occupied_boxes(sid: int, exclude_node: int | None = None) -> list[tuple]:
    """배치에 쓰는, 이미 자리를 차지한 노드들의 좌표 (x, y, 종류)."""
    s = get_session(sid)
    boxes = [(s["center_x"], s["center_y"], "center")]
    with connect() as c:
        for r in c.execute("SELECT id, pos_x, pos_y FROM nodes WHERE session_id = ? AND pos_x IS NOT NULL", (sid,)):
            if r["id"] != exclude_node:
                boxes.append((r["pos_x"], r["pos_y"], "qa"))
        for r in c.execute("SELECT pos_x, pos_y FROM files WHERE session_id = ? AND pos_x IS NOT NULL", (sid,)):
            boxes.append((r["pos_x"], r["pos_y"], "file"))
    return boxes


# ── 연결선 ──

def insert_edge(sid: int, source_id: int | None, target_id: int, kind: str, relation: str, origin: str,
                status: str = "ok", confidence: float | None = None, evidence: str | None = None,
                evidence_start: int | None = None, evidence_end: int | None = None, locked: int = 0) -> int:
    with connect() as c:
        return c.execute(
            """INSERT INTO edges (session_id, source_id, target_id, kind, relation, origin, status,
                                  confidence, evidence, evidence_start, evidence_end, locked, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (sid, source_id, target_id, kind, relation, origin, status, confidence, evidence,
             evidence_start, evidence_end, locked, now()),
        ).lastrowid


def get_edge(eid: int) -> dict | None:
    with connect() as c:
        row = c.execute("SELECT * FROM edges WHERE id = ?", (eid,)).fetchone()
    return dict(row) if row else None


def update_edge(eid: int, **fields) -> None:
    if not fields:
        return
    cols = _set_clause(fields, EDGE_COLUMNS)
    with connect() as c:
        c.execute(f"UPDATE edges SET {cols} WHERE id = ?", (*fields.values(), eid))


def delete_edge(eid: int) -> None:
    with connect() as c:
        c.execute("DELETE FROM edges WHERE id = ?", (eid,))


def edges_for_target(nid: int) -> list[dict]:
    with connect() as c:
        return [dict(r) for r in c.execute("SELECT * FROM edges WHERE target_id = ? ORDER BY id", (nid,))]


def edge_between(a: int, b: int) -> dict | None:
    with connect() as c:
        row = c.execute(
            """SELECT * FROM edges WHERE (source_id = ? AND target_id = ?) OR (source_id = ? AND target_id = ?)""",
            (a, b, b, a),
        ).fetchone()
    return dict(row) if row else None


def has_locked_edges(nid: int) -> bool:
    with connect() as c:
        return c.execute("SELECT 1 FROM edges WHERE target_id = ? AND locked = 1", (nid,)).fetchone() is not None


def delete_auto_edges(nid: int) -> None:
    """사용자가 확정·수정하지 않은 연결만 지운다 (다시 분석할 때)."""
    with connect() as c:
        c.execute("DELETE FROM edges WHERE target_id = ? AND locked = 0", (nid,))


# ── 자료 파일 ──

def file_public(row) -> dict:
    return {k: row[k] for k in FILE_PUBLIC}


def create_file(sid: int, filename: str, stored_name: str, mime: str, size: int, pos: tuple) -> dict:
    with connect() as c:
        fid = c.execute(
            """INSERT INTO files (session_id, filename, stored_name, mime, size, pos_x, pos_y, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (sid, filename, stored_name, mime, size, pos[0], pos[1], now()),
        ).lastrowid
    touch_session(sid)
    return get_file(fid, public=True)


def get_file(fid: int, public: bool = False) -> dict | None:
    with connect() as c:
        row = c.execute("SELECT * FROM files WHERE id = ?", (fid,)).fetchone()
    if not row:
        return None
    return file_public(row) if public else dict(row)


def update_file_pos(fid: int, x: float, y: float) -> None:
    with connect() as c:
        c.execute("UPDATE files SET pos_x = ?, pos_y = ? WHERE id = ?", (x, y, fid))


def delete_file(fid: int) -> None:
    with connect() as c:
        c.execute("DELETE FROM files WHERE id = ?", (fid,))


def link_file(fid: int, nid: int) -> None:
    with connect() as c:
        c.execute("INSERT OR IGNORE INTO file_links (file_id, node_id) VALUES (?, ?)", (fid, nid))


def unlink_file(fid: int, nid: int) -> None:
    with connect() as c:
        c.execute("DELETE FROM file_links WHERE file_id = ? AND node_id = ?", (fid, nid))

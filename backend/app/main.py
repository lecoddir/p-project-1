"""FastAPI 서버.

- 채팅: 답변 모델 출력을 SSE로 중계하고, 답변이 끝나면 노드 판단 모델로 그래프를 갱신한다.
- 그래프 편집: 부모·관계 수정(확정), 보조 연결 추가·삭제, 노드 위치 저장.
- 자료 파일: PDF/.docx 업로드·다운로드·연결.
- 샘플 대화 불러오기, 평가용 내보내기.
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StrictInt

from . import baseline_service, config, db, layout, llm, textutil
from . import judge as judge_mod
from .graph_engines.registry import BASELINE, create_engine
from .graph_engines.proposed import ENGINE_IDS
from .graph_engines.baseline import core as baseline_core
from .graph_engines.interface import EngineRequest, Turn
from .graph_engines.validation import validate_result

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("context-map")

RELATIONS = set(textutil.RELATION_LABELS)
# 판단 모델이 이 확률 이상으로 답변 AI와 다른 출발점을 고르면 '확인 필요'로 남긴다
LINK_DISAGREE_P = 0.7
# 판단은 답변 앞부분(judge.ANSWER_HEAD_CHARS)만 본다. 마크다운 기호를 감안해 조금 넉넉히 모이면 미리 판단한다.
EARLY_JUDGE_CHARS = judge_mod.ANSWER_HEAD_CHARS + 150


class JudgeHolder:
    """미리 준비한 로컬 판단 모델을 한 번 불러온다. 모델을 자동 다운로드하지 않는다."""

    def __init__(self):
        self.judge: judge_mod.Judge | None = None
        self.error: str | None = None
        self.ready = threading.Event()
        self._started = False
        self._start_lock = threading.Lock()

    def start(self) -> None:
        with self._start_lock:
            if self._started:
                return
            self._started = True
        if config.JUDGE_MODE != "model":
            self.ready.set()
            return
        threading.Thread(target=self._load, name="judge-loader", daemon=True).start()

    def _load(self) -> None:
        try:
            log.info("노드 판단 모델 불러오는 중: %s", config.JUDGE_EMBED_REPO)
            self.judge = judge_mod.Judge()
            log.info("노드 판단 모델 준비 완료 (%.0f ms)", self.judge.embedder.load_ms)
        except Exception as e:  # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"
            log.exception("노드 판단 모델을 불러오지 못했어요")
        finally:
            self.ready.set()

    def get(self, timeout: float = 120) -> judge_mod.Judge | None:
        self.ready.wait(timeout)
        return self.judge


holder = JudgeHolder()  # legacy evaluation entry point
service_readiness = baseline_service.Readiness()
_background: set[asyncio.Task] = set()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    db.init()
    db.recover_interrupted()
    service_readiness.start()
    if config.ANSWER_MOCK:
        log.info("명시적 mock 답변 모드로 실행합니다.")
    else:
        log.info("답변 모델: %s", llm.provider_label())
    yield


app = FastAPI(title="AI 대화 맥락 지도", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── 요청 본문 ──

class SessionIn(BaseModel):
    title: str | None = Field(default=None, max_length=100)
    engine_id: Literal["baseline_openai_replay","ecp_v1","mhrp_v1","gasp_v1"] | None = None


class ParentsIn(BaseModel):
    parents: list[StrictInt | Literal["ROOT"]] = Field(min_length=1)


class SessionPatch(BaseModel):
    title: str = Field(min_length=1, max_length=100)


class QuoteIn(BaseModel):
    node_id: int
    text: str = Field(min_length=1, max_length=4000)
    start: int | None = None
    end: int | None = None


class AskIn(BaseModel):
    question: str = Field(default="", max_length=8000)
    quote: QuoteIn | None = None


class NodePatch(BaseModel):
    title: str | None = Field(default=None, max_length=60)


class EdgeIn(BaseModel):
    source_id: int
    target_id: int
    relation: str = "elaborate"


class EdgePatch(BaseModel):
    source_id: int | None = None  # 보낸 경우에만 반영. null 이면 중심(새 주제)
    relation: str | None = None


class XY(BaseModel):
    id: int
    x: float
    y: float


class PositionsIn(BaseModel):
    center: dict[str, float] | None = None
    nodes: list[XY] = []
    files: list[XY] = []


class LinkIn(BaseModel):
    node_id: int


class TurnIn(BaseModel):
    q: str
    a: str
    title: str | None = None
    summary: str | None = None
    quote: dict | None = None


class ImportIn(BaseModel):
    title: str = Field(default="가져온 대화", max_length=100)
    engine_id: Literal["baseline_openai_replay","ecp_v1","mhrp_v1","gasp_v1"] | None = None
    turns: list[TurnIn] = Field(min_length=1)


# ── 공통 ──

def sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def require_session(sid: int) -> dict:
    session = db.get_session(sid)
    if not session:
        raise HTTPException(404, "대화를 찾을 수 없어요.")
    return session


def require_node(nid: int) -> dict:
    node = db.get_node(nid)
    if not node:
        raise HTTPException(404, "문답을 찾을 수 없어요.")
    return node


def run_judge(node: dict, cands: list[dict]) -> judge_mod.Decision:
    judge = holder.get(timeout=120) if config.JUDGE_MODE != "baseline" else None
    return baseline_core.run_local(node, cands, local_judge=judge, mode=config.JUDGE_MODE,
                                   load_error="model_unavailable" if holder.error else None)


def place_node(sid: int, nid: int, parent: dict | None) -> tuple[float, float]:
    if parent and parent.get("pos_x") is not None:
        anchor = (parent["pos_x"], parent["pos_y"], "qa")
    else:
        session = db.get_session(sid)
        anchor = (session["center_x"], session["center_y"], "center")
    return layout.place_below(anchor, db.occupied_boxes(sid, exclude_node=nid))


def apply_answer_link(decision: judge_mod.Decision, node: dict, cands: list[dict]) -> judge_mod.Decision:
    """Compatibility entry point; service and replay share this preserved core."""
    return baseline_core.apply_answer_link(decision, node, cands, judge=holder.judge)


def decide_early(snapshot: dict) -> judge_mod.Decision:
    """답변이 스트리밍되는 도중, 앞부분만으로 미리 판단한다 (판단은 답변 앞부분만 보므로 결과가 같다)."""
    return run_judge(snapshot, db.nodes_for_judge(snapshot["session_id"], snapshot["seq"]))


def store_auto_graph(sid: int, nid: int, decision: judge_mod.Decision, valid: bool,
                     node_fields: dict | None = None, snapshot: dict | None = None) -> bool:
    """Commit graph and completed node together, giving manual edits priority."""
    with db.connect() as conn:
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        if db.finish_locked_analysis(nid, connection=conn):
            return False
        conn.execute("DELETE FROM edges WHERE target_id = ? AND locked = 0", (nid,))
        if valid:
            rows = [(sid, decision.parent_id, nid, "primary", decision.relation, decision.origin, decision.status,
                     decision.confidence, decision.evidence, decision.evidence_start, decision.evidence_end, 0, db.now())]
            seen = {decision.parent_id}
            for ref_id, relation in decision.refs:
                if ref_id not in seen:
                    rows.append((sid, ref_id, nid, "ref", relation, decision.origin, decision.status,
                                 None, None, None, None, 0, db.now()))
                    seen.add(ref_id)
            conn.executemany("""INSERT INTO edges
                (session_id, source_id, target_id, kind, relation, origin, status,
                 confidence, evidence, evidence_start, evidence_end, locked, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", rows)
        if node_fields is not None:
            fields = dict(node_fields)
            current = conn.execute("SELECT * FROM nodes WHERE id = ? AND session_id = ?", (nid, sid)).fetchone()
            if current is None:
                raise ValueError("분석 대상 문답이 없어요.")
            # Position writes can arrive without locking an edge. Only give a
            # new node its initial position; an existing/saved position wins.
            if current["pos_x"] is not None or current["pos_y"] is not None:
                fields.pop("pos_x", None)
                fields.pop("pos_y", None)
            if snapshot is not None:
                for key in ("title", "summary"):
                    if current[key] != snapshot[key]:
                        fields.pop(key, None)
            db.update_node(nid, connection=conn, **fields)
    return True


def analyze_node(nid: int, decision: judge_mod.Decision | None = None, *, deadline: float | None = None,
                 preliminary_answer: str | None = None) -> dict:
    from . import service_graph
    node = require_node(nid)
    engine = require_session(node["session_id"])["engine_id"]
    if engine in ENGINE_IDS:
        return asyncio.run(service_graph.run(nid, deadline=deadline))
    if engine == BASELINE and (config.APP_MODE == "service" or config.JUDGE_MODE == "model"):
        return asyncio.run(service_graph.run(nid, deadline=deadline, baseline=True, preliminary_answer=preliminary_answer))
    # Explicit legacy B0 mode in offline tests has no model loading or ONNX execution.
    try:
        return analyze_local(nid, decision, preliminary_answer=preliminary_answer)
    finally:
        db.update_node(nid, graph_work_due=0)


def analyze_local(nid: int, decision: judge_mod.Decision | None = None, *, local_judge=None,
                  preliminary_answer: str | None = None, job=None) -> dict:
    started = time.perf_counter()
    node = db.get_node(nid, with_emb=True)
    if node is None:
        raise HTTPException(404, "문답이 삭제되었어요.")
    sid = node["session_id"]
    engine_id = require_session(sid)["engine_id"]
    if db.finish_locked_analysis(nid):
        return {"node": db.get_node(nid), "edges": db.edges_for_target(nid)}
    cands = db.nodes_for_judge(sid, node["seq"])
    history = []
    if engine_id != BASELINE:
        for c in cands:
            previous = json.loads(c.get("judge_detail") or "{}").get("graph_engine", {})
            if previous.get("engine_id") == engine_id:
                resolved = previous.get("status") == "resolved" and not previous.get("diagnostics", {}).get("validation_issues")
                history.append({**previous, "parents": previous["parents"] if resolved else []})
    request = EngineRequest(str(sid), str(nid), node["question"], node["answer"],
        prefix=tuple(Turn(str(sid), str(c["id"]), c["question"], c["answer"],
                          c["title"] or "", c["summary"] or "") for c in cands),
        previous_graph=tuple(history),
        metadata={"title": node["title"], "summary": node["summary"], "link": json.loads(node["ai_link"] or "null")},
        quote={"turn_id": str(node["quote_node_id"]), "text": node["quote_text"],
               "start": node["quote_start"], "end": node["quote_end"]} if node.get("quote_node_id") else None,
        metadata_mode="service")
    if engine_id == BASELINE:
        if preliminary_answer is not None:
            decision = baseline_core.run_local({**node,"answer":preliminary_answer}, cands,
                                                local_judge=local_judge, mode=config.JUDGE_MODE)
        engine = create_engine(engine_id, local_judge=local_judge, mode=config.JUDGE_MODE)
        graph_result, decision = engine.decide_service(node, cands, preliminary=decision)
        if job and graph_result["diagnostics"].get("degraded"):
            raise RuntimeError("baseline_model_failed")
    else:
        engine = create_engine(engine_id)
        try:
            graph_result = asyncio.run(engine.predict(request))
        except Exception as exc:
            graph_result = {"session_id": request.session_id, "turn_id": request.turn_id,
                            "engine_id": engine_id, "status": "error", "parents": [], "review_required": False,
                            "diagnostics": {"error_category": type(exc).__name__}, "usage": {}, "timing": {}}
        decision = judge_mod.Decision(None, "elaborate", "judge", "ok")
    issues = validate_result(graph_result, request)
    if not isinstance(graph_result, dict):
        graph_result = {"status": "error", "raw_result": graph_result}
    if graph_result.get("engine_id") != getattr(engine, "engine_id", engine_id):
        issues.append("engine_mismatch")
    diagnostics = graph_result.get("diagnostics")
    if not isinstance(diagnostics, dict):
        diagnostics = graph_result["diagnostics"] = {}
    diagnostics["validation_issues"] = issues
    valid = not issues and graph_result.get("status") == "resolved"
    if valid:
        ids = {str(c["id"]): c["id"] for c in cands}
        parents = graph_result["parents"]
        primary = diagnostics.get("primary_parent")
        primary = primary if primary in parents else parents[0]
        ref_relations = dict(decision.refs)
        decision.parent_id = None if primary == "ROOT" else ids[primary]
        if engine_id != BASELINE:
            relation = diagnostics.get("relation")
            decision.relation = relation if relation in RELATIONS else ("new_topic" if primary == "ROOT" else "elaborate")
        decision.refs = [(ids[p], ref_relations.get(ids[p], "compare")) for p in parents if p != primary]
        decision.status = "review" if graph_result["review_required"] else decision.status
    # A user may have confirmed an edge while local inference was running.
    if db.finish_locked_analysis(nid):
        return {"node": db.get_node(nid), "edges": db.edges_for_target(nid)}
    parent = next((c for c in cands if c["id"] == decision.parent_id), None)

    title = (node["title"] or "").strip() or textutil.fallback_title(
        node["question"], parent["title"] if parent else None, decision.relation, node["quote_text"]
    )
    summary = (node["summary"] or "").strip() or textutil.first_sentence(node["answer"])
    pos_x, pos_y = place_node(sid, nid, parent)

    detail = {**decision.detail, "graph_engine": graph_result}
    relation_status = graph_result.get("status") if not issues else "error"
    fields = dict(title=title[:60], summary=summary[:120], state="done", graph_status=relation_status,
                  error="그래프 출력 검증 실패: 연결을 저장하지 않았어요." if relation_status=="error" else None,
                  judge_ms=round(decision.ms, 1), judge_detail=detail, pos_x=pos_x, pos_y=pos_y)
    if job:
        baseline_service.stage(node, decision, valid, fields, *job, started, preliminary_answer is not None)
        return {"node": db.get_node(nid), "edges": db.edges_for_target(nid)}
    if decision.q_emb is not None:
        fields.update(q_emb=judge_mod.to_blob(decision.q_emb), a_emb=judge_mod.to_blob(decision.a_emb),
                      emb_model=decision.emb_model)
    if not store_auto_graph(sid, nid, decision, valid, fields, node):
        return {"node": db.get_node(nid), "edges": db.edges_for_target(nid)}
    for cid, (q, a) in decision.updated.items():
        db.update_node(cid, q_emb=judge_mod.to_blob(q), a_emb=judge_mod.to_blob(a), emb_model=decision.emb_model)
    db.touch_session(sid)
    # The graph and node are committed. Persist the clock sample separately so
    # the measured interval includes these writes, without timing its own journal.
    elapsed = time.perf_counter() - started
    graph_result["engine_timing"] = graph_result.get("timing")
    graph_result["timing"] = {"graph_seconds": elapsed, "scope": "fixed_qa_through_committed_graph",
                              "preliminary_decision_during_answer": False, "used_original_answer_prefix": preliminary_answer is not None}
    db.update_unlocked_node(nid, judge_detail=detail)
    return {"node": db.get_node(nid), "edges": db.edges_for_target(nid)}


def import_conversation(title: str, turns: list[dict], engine_id: str | None = None) -> int:
    """문답 목록을 새 대화로 가져온다. 문답마다 판단 모델이 순서대로 연결을 정한다."""
    session = db.create_session(title, engine_id)
    seq_to_id: dict[int, int] = {}
    for seq, turn in enumerate(turns, start=1):
        quote = None
        q = turn.get("quote") or {}
        if q.get("from") in seq_to_id and q.get("text"):
            quote = {"node_id": seq_to_id[q["from"]], "text": q["text"]}
        node = db.create_node(session["id"], turn["q"], quote=quote, answer=turn["a"], state="analyzing",
                              title=(turn.get("title") or "")[:60], summary=(turn.get("summary") or "")[:120])
        seq_to_id[seq] = node["id"]
        analyze_node(node["id"])
    return session["id"]


# ── 상태 ──

@app.get("/api/status")
def status():
    return {
        "graph_engines": [BASELINE,*ENGINE_IDS], "development_default": config.GRAPH_ENGINE,
        "answer": {
            "mock": config.ANSWER_MOCK,
            "provider": config.ANSWER_PROVIDER,
            "model": config.ANSWER_MODEL,
            "label": llm.provider_label(),
            "key_name": {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}.get(config.ANSWER_PROVIDER, "ANSWER_API_KEY"),
        },
        "judge": {
            "mode": config.JUDGE_MODE,
            "model": config.JUDGE_EMBED_REPO,
            "ready": service_readiness.load_ms is not None or config.JUDGE_MODE != "model",
            "loading": config.JUDGE_MODE == "model" and not service_readiness.ready.is_set(),
            "error": service_readiness.error,
            "load_ms": service_readiness.load_ms,
            "accept": config.JUDGE_ACCEPT,
        },
    }


# ── 대화(세션) ──

@app.get("/api/sessions")
def list_sessions():
    return db.list_sessions()


@app.post("/api/sessions")
def create_session(body: SessionIn):
    return db.create_session((body.title or "").strip() or "새 대화",body.engine_id)


@app.get("/api/sessions/{sid}")
def get_session(sid: int):
    state = db.session_state(sid)
    if not state:
        raise HTTPException(404, "대화를 찾을 수 없어요.")
    return state


@app.patch("/api/sessions/{sid}")
def rename_session(sid: int, body: SessionPatch):
    require_session(sid)
    db.update_session(sid, title=body.title.strip())
    return db.get_session(sid)


@app.delete("/api/sessions/{sid}")
def delete_session(sid: int):
    require_session(sid)
    for name in db.delete_session(sid):
        (config.UPLOAD_DIR / name).unlink(missing_ok=True)
    return {"ok": True}


@app.post("/api/sessions/{sid}/positions")
def save_positions(sid: int, body: PositionsIn):
    require_session(sid)
    if body.center:
        db.update_session(sid, center_x=body.center.get("x", 0), center_y=body.center.get("y", 0))
    with db.connect() as c:
        c.executemany(
            "UPDATE nodes SET pos_x = ?, pos_y = ? WHERE id = ? AND session_id = ?",
            [(p.x, p.y, p.id, sid) for p in body.nodes],
        )
        c.executemany(
            "UPDATE files SET pos_x = ?, pos_y = ? WHERE id = ? AND session_id = ?",
            [(p.x, p.y, p.id, sid) for p in body.files],
        )
    return {"ok": True}


# ── 채팅 ──

def settle_analysis_failure(nid: int) -> dict | None:
    """Finalize the stored answer even if the SSE reader has disconnected."""
    with db.manual_graph_edit(), db.connect() as conn:
        if db.get_node(nid) is None:
            return None
        conn.execute("""UPDATE nodes SET graph_work_due=0 WHERE id=? AND NOT EXISTS
            (SELECT 1 FROM service_graph_jobs WHERE node_id=?)""", (nid,nid))
        if db.finish_locked_analysis(nid, connection=conn):
            return {"node": db.get_node(nid), "edges": db.edges_for_target(nid)}
        db.update_node(nid, connection=conn, state="done", graph_status="error", error="연결 분석에 실패했어요.")
    return None


class TurnResponse(StreamingResponse):
    """Settle even a disconnect before the SSE generator is entered."""
    def __init__(self, nid, deadline, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.nid = nid
        self.deadline = deadline

    async def __call__(self, scope, receive, send):
        try:
            async with asyncio.timeout(max(0,self.deadline-time.monotonic())):
                await super().__call__(scope, receive, send)
        finally:
            try:
                await self.body_iterator.aclose()
            finally:
                with db.connect() as conn:
                    conn.execute("""UPDATE nodes SET state='error',graph_work_due=0,error=?
                        WHERE id=? AND state='answering'""", ("답변 생성이 중단되었어요.", self.nid))


@app.post("/api/sessions/{sid}/ask")
async def ask(sid: int, body: AskIn):
    from .service_graph import TURN_SECONDS
    deadline = time.monotonic() + TURN_SECONDS
    session = require_session(sid)
    question = body.question.strip()
    quote = None
    if body.quote:
        source = db.get_node(body.quote.node_id)
        if source and source["session_id"] == sid and (body.quote.text in source["answer"]
                or body.quote.text in textutil.plain_text(source["answer"])):
            quote = body.quote.model_dump()
        else:
            raise HTTPException(400,"이 대화의 답변 원문에서 인용을 선택해 주세요.")
    if not question and not quote:
        raise HTTPException(400, "질문을 입력하세요.")
    question = question or "이 부분을 더 자세히 설명해줘."

    proposed = session["engine_id"] in ENGINE_IDS
    try:
        node = db.create_node(sid, question, quote=quote,sequential=True)
    except db.SessionBusy as exc:
        raise HTTPException(409,str(exc)) from None
    if node["seq"] == 1 and session["title"] == "새 대화":
        db.update_session(sid, title=textutil.fallback_title(question)[:40])
    history = db.history_for_answer(sid, node["seq"], config.ANSWER_HISTORY_CHARS)
    messages = llm.build_conversation(history, node["seq"], question, quote["text"] if quote else None,include_links=not proposed)

    async def events():
        cleaner = llm.StreamCleaner()
        parts: list[str] = []
        streamed = 0
        preliminary_answer = None
        done = False
        try:
            yield sse({"type": "node", "node": node})
            stream = llm.stream_answer_only if proposed else llm.stream_answer
            async for piece in stream(messages):
                visible = cleaner.feed(piece)
                if visible:
                    parts.append(visible)
                    streamed += len(visible)
                    yield sse({"type": "delta", "node_id": node["id"], "text": visible})
                    if session["engine_id"] == BASELINE and preliminary_answer is None and streamed >= EARLY_JUDGE_CHARS:
                        preliminary_answer = "".join(parts)
            rest = cleaner.finish()
            if rest:
                parts.append(rest)
                yield sse({"type": "delta", "node_id": node["id"], "text": rest})
            answer = "".join(parts).strip()
            if not answer:
                raise RuntimeError("답변 모델이 빈 답변을 보냈어요.")
            done = True
        except Exception as e:  # noqa: BLE001
            message = llm.friendly_error(e)
            log.warning("답변 생성 실패 (%s)",type(e).__name__)
            db.update_node(node["id"], answer="".join(parts).strip(), state="error", error=message,graph_work_due=0)
            yield sse({"type": "error", "node_id": node["id"], "message": message})
            return
        finally:
            if not done:  # 브라우저가 연결을 끊은 경우
                current = db.get_node(node["id"])
                if current and current["state"] == "answering":
                    db.update_node(node["id"], answer="".join(parts).strip(), state="error",graph_work_due=0,
                                   error="답변 생성이 중단되었어요.")

        link = cleaner.link
        db.update_node(node["id"], answer=answer, state="analyzing", title=(cleaner.title or "")[:60],
                       summary=(cleaner.summary or "")[:120], ai_link=json.dumps(link) if link else "")

        # No await between persisting the complete answer and handing it to its independent owner.
        if not db.get_node(node["id"]):
            return
        limits = {"deadline": deadline}
        if preliminary_answer is not None:
            limits["preliminary_answer"] = preliminary_answer
        def complete_graph():
            try:
                result = analyze_node(node["id"], None, **limits)
                return {"type": "graph", **result} if result.get("node") else None
            except Exception as exc:
                log.warning("그래프 분석 실패 (%s)", type(exc).__name__)
                locked = settle_analysis_failure(node["id"])
                if locked:
                    return {"type": "graph", **locked}
                return {"type": "error", "stage": "graph", "node_id": node["id"], "message": "연결 분석에 실패했어요."}
        task = asyncio.create_task(asyncio.to_thread(complete_graph))
        _background.add(task)
        task.add_done_callback(_background.discard)
        yield sse({"type": "answer_done", "node_id": node["id"]})
        result = await asyncio.shield(task)
        if result:
            yield sse(result)

    return TurnResponse(
        node["id"], deadline, events(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── 문답 노드 ──

@app.patch("/api/nodes/{nid}")
def patch_node(nid: int, body: NodePatch):
    require_node(nid)
    if body.title is not None and body.title.strip():
        db.update_node(nid, title=body.title.strip())
    return db.get_node(nid)


@app.post("/api/nodes/{nid}/reanalyze")
async def reanalyze(nid: int):
    status = db.begin_analysis(nid)
    if status == "missing":
        raise HTTPException(404, "문답을 찾을 수 없어요.")
    if status == "empty":
        raise HTTPException(400, "완성된 답변이 필요해요.")
    if status == "busy":
        raise HTTPException(409, "이 대화에서 처리 중인 문답이 있어요.")
    if status == "locked":
        raise HTTPException(409, "사용자가 확정하거나 고친 연결은 다시 분석하지 않아요.")
    try:
        return await asyncio.to_thread(analyze_node, nid)
    except Exception:
        locked = settle_analysis_failure(nid)
        if locked:
            return locked
        raise


# ── 연결선 ──

def validate_manual_parents(target: dict, parents: list[int | None]) -> None:
    """Validate the complete proposed incoming set before changing any edge."""
    prior = [n for n in db.session_state(target["session_id"])["nodes"] if n["seq"] < target["seq"]]
    request = EngineRequest(str(target["session_id"]), str(target["id"]), target["question"], target["answer"],
        prefix=tuple(Turn(str(target["session_id"]), str(n["id"]), n["question"], n["answer"]) for n in prior),
        metadata_mode="service")
    proposed = {"session_id": request.session_id, "turn_id": request.turn_id, "engine_id": "manual",
                "status": "resolved", "parents": ["ROOT" if n is None else str(n) for n in parents],
                "review_required": False, "diagnostics": {}, "usage": {}, "timing": {}}
    if validate_result(proposed, request):
        raise HTTPException(400, "부모 집합은 이전 문답들이거나 중심 단독이어야 해요.")


@app.get("/api/sessions/{sid}/pending")
def pending_nodes(sid:int):
    state=get_session(sid)
    return [n for n in state["nodes"] if n["graph_status"]=="pending"]


@app.put("/api/sessions/{sid}/nodes/{nid}/parents")
@db.manual_graph_edit()
def confirm_parents(sid:int,nid:int,body:ParentsIn):
    from .service_store import install_parents
    node=require_node(nid)
    if node["session_id"]!=sid:raise HTTPException(404,"이 대화의 문답이 아니에요.")
    if not node["answer"] or node["state"] in ("answering","error"):
        raise HTTPException(409,"답변이 완료된 뒤에 연결할 수 있어요.")
    parents=[None if p=="ROOT" else p for p in body.parents]
    validate_manual_parents(node,parents)
    with db.connect() as conn:
        for parent in parents:
            if parent is not None and not conn.execute(
                "SELECT 1 FROM nodes WHERE id=? AND session_id=? AND seq<? AND state='done' AND answer!=''",
                (parent,sid,node["seq"])).fetchone():
                raise HTTPException(400,"같은 대화의 완료된 이전 문답을 골라 주세요.")
        install_parents(conn,node,parents,manual=True)
        placement = {}
        if node["pos_x"] is None or node["pos_y"] is None:
            primary = db.get_node(parents[0]) if parents[0] is not None else None
            placement["pos_x"],placement["pos_y"] = place_node(sid,nid,primary)
        db.update_node(nid,connection=conn,state="done",graph_status="manual",error=None,**placement)
    db.touch_session(sid)
    return {"node":db.get_node(nid),"edges":db.edges_for_target(nid)}


@app.post("/api/sessions/{sid}/edges")
@db.manual_graph_edit()
def create_ref_edge(sid: int, body: EdgeIn):
    require_session(sid)
    a, b = db.get_node(body.source_id), db.get_node(body.target_id)
    if not a or not b or a["session_id"] != sid or b["session_id"] != sid or a["id"] == b["id"]:
        raise HTTPException(400, "같은 대화의 서로 다른 두 문답을 골라 주세요.")
    if body.relation not in RELATIONS - {"new_topic"}:
        raise HTTPException(400, "알 수 없는 관계 유형이에요.")
    if a["seq"] >= b["seq"]:
        raise HTTPException(400, "부모는 대상보다 앞선 문답이어야 해요.")
    if any(edge["source_id"] is None for edge in db.edges_for_target(b["id"])):
        raise HTTPException(400, "중심 연결과 문답 연결을 함께 저장할 수 없어요. 주 부모를 먼저 바꿔 주세요.")
    if db.edge_between(a["id"], b["id"]):
        raise HTTPException(409, "이미 연결된 문답이에요.")
    validate_manual_parents(b, [e["source_id"] for e in db.edges_for_target(b["id"])] + [a["id"]])
    kind = "ref" if db.edges_for_target(b["id"]) else "primary"
    eid = db.insert_edge(sid, a["id"], b["id"], kind, body.relation, "user", "ok", locked=1)
    db.finish_locked_analysis(b["id"])
    db.touch_session(sid)
    return db.get_edge(eid)


@app.patch("/api/edges/{eid}")
@db.manual_graph_edit()
def patch_edge(eid: int, body: EdgePatch):
    """연결 수정 또는 확정. 사용자가 손댄 연결은 잠겨서 이후 자동 분석이 덮어쓰지 않는다."""
    edge = db.get_edge(eid)
    if not edge:
        raise HTTPException(404, "연결을 찾을 수 없어요.")
    target = db.get_node(edge["target_id"])
    fields: dict = {"status": "ok", "locked": 1}
    duplicate_id = None

    source_id = edge["source_id"]
    if "source_id" in body.model_fields_set and body.source_id is None and any(
        other["id"] != eid for other in db.edges_for_target(target["id"])
    ):
        raise HTTPException(400, "보조 연결을 먼저 삭제한 뒤 중심으로 바꿔 주세요.")
    if "source_id" in body.model_fields_set and body.source_id != edge["source_id"]:
        if edge["kind"] != "primary":
            raise HTTPException(400, "보조 연결은 지우고 다시 이어 주세요.")
        if body.source_id is not None:
            src = db.get_node(body.source_id)
            if not src or src["session_id"] != edge["session_id"] or src["seq"] >= target["seq"]:
                raise HTTPException(400, "부모는 같은 대화에서 이 문답보다 앞선 문답이어야 해요.")
            dup = db.edge_between(body.source_id, target["id"])
            if dup and dup["id"] != eid:
                duplicate_id = dup["id"]
        source_id = body.source_id
        fields.update(source_id=source_id, origin="user", confidence=None, evidence=None,
                      evidence_start=None, evidence_end=None)

    relation = body.relation or edge["relation"]
    if relation not in RELATIONS:
        raise HTTPException(400, "알 수 없는 관계 유형이에요.")
    if source_id is None:
        relation = "new_topic"
    elif relation == "new_topic":
        relation = "elaborate"
    if relation != edge["relation"]:
        fields.update(relation=relation, origin="user")

    validate_manual_parents(target, [source_id if e["id"] == eid else e["source_id"]
        for e in db.edges_for_target(target["id"]) if e["id"] != duplicate_id])
    if duplicate_id is not None:
        db.delete_edge(duplicate_id)  # duplicate role removed only after all validation succeeds
    db.update_edge(eid, **fields)
    db.finish_locked_analysis(target["id"])
    db.touch_session(edge["session_id"])
    return {"edges": db.edges_for_target(target["id"])}


@app.delete("/api/edges/{eid}")
@db.manual_graph_edit()
def delete_edge(eid: int):
    edge = db.get_edge(eid)
    if not edge:
        raise HTTPException(404, "연결을 찾을 수 없어요.")
    if edge["kind"] == "primary":
        raise HTTPException(400, "주 연결은 지울 수 없어요. 부모를 '중심(새 주제)'으로 바꿔 주세요.")
    db.delete_edge(eid)
    with db.connect() as conn:
        conn.execute("UPDATE edges SET locked=1 WHERE target_id=? AND kind='primary'",(edge["target_id"],))
        db.finish_locked_analysis(edge["target_id"],connection=conn)
    db.touch_session(edge["session_id"])
    return {"ok": True}


# ── 자료 파일 ──

@app.post("/api/sessions/{sid}/files")
async def upload_file(sid: int, node_id: int = Form(...), file: UploadFile = File(...)):
    require_session(sid)
    node = db.get_node(node_id)
    if not node or node["session_id"] != sid:
        raise HTTPException(400, "자료를 연결할 문답을 골라 주세요.")
    filename = Path(file.filename or "자료").name[:200]
    ext = Path(filename).suffix.lower()
    if ext not in config.ALLOWED_UPLOADS:
        raise HTTPException(400, "PDF 또는 Word(.docx) 파일만 올릴 수 있어요.")

    stored = f"{uuid.uuid4().hex}{ext}"
    dest = config.UPLOAD_DIR / stored
    limit = config.MAX_UPLOAD_MB * 1024 * 1024
    size = 0
    with dest.open("wb") as out:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                break
            out.write(chunk)
    if size > limit:
        dest.unlink(missing_ok=True)
        raise HTTPException(413, f"파일이 너무 커요. {config.MAX_UPLOAD_MB}MB 이하로 올려 주세요.")

    anchor = (node["pos_x"] or 0, node["pos_y"] or 0, "qa")
    pos = layout.place_beside(anchor, db.occupied_boxes(sid), "file")
    item = db.create_file(sid, filename, stored, config.ALLOWED_UPLOADS[ext], size, pos)
    db.link_file(item["id"], node_id)
    return {"file": item, "link": {"file_id": item["id"], "node_id": node_id}}


@app.get("/api/files/{fid}")
def download_file(fid: int):
    item = db.get_file(fid)
    path = config.UPLOAD_DIR / item["stored_name"] if item else None
    if not item or not path.exists():
        raise HTTPException(404, "파일을 찾을 수 없어요.")
    return FileResponse(path, media_type=item["mime"], filename=item["filename"])


@app.delete("/api/files/{fid}")
def remove_file(fid: int):
    item = db.get_file(fid)
    if not item:
        raise HTTPException(404, "파일을 찾을 수 없어요.")
    db.delete_file(fid)
    (config.UPLOAD_DIR / item["stored_name"]).unlink(missing_ok=True)
    db.touch_session(item["session_id"])
    return {"ok": True}


@app.post("/api/files/{fid}/links")
def add_file_link(fid: int, body: LinkIn):
    item = db.get_file(fid)
    node = db.get_node(body.node_id)
    if not item or not node or node["session_id"] != item["session_id"]:
        raise HTTPException(400, "같은 대화의 문답에만 연결할 수 있어요.")
    db.link_file(fid, body.node_id)
    return {"file_id": fid, "node_id": body.node_id}


@app.delete("/api/files/{fid}/links/{nid}")
def remove_file_link(fid: int, nid: int):
    db.unlink_file(fid, nid)
    return {"ok": True}


# ── 가져오기·내보내기 ──

@app.post("/api/sample")
async def load_sample():
    if config.APP_MODE != "test" or not config.ANSWER_MOCK:
        raise HTTPException(403, "데모 대화는 개발용 테스트 환경에서만 불러올 수 있어요.")
    data = json.loads(config.SAMPLE_PATH.read_text(encoding="utf-8"))
    ids = []
    for conv in data["conversations"]:
        ids.append(await asyncio.to_thread(import_conversation, f"[샘플] {conv['title']}", conv["turns"]))
    return {"session_ids": ids}


@app.post("/api/import")
async def import_turns(body: ImportIn):
    sid = await asyncio.to_thread(import_conversation, body.title, [t.model_dump() for t in body.turns], body.engine_id)
    return {"session_id": sid}


@app.get("/api/sessions/{sid}/export")
def export_session(sid: int):
    """평가 스크립트(app.evaluate)가 읽는 형식으로 내보낸다. 사용자가 고친 연결이 곧 정답 라벨이 된다."""
    state = db.session_state(sid)
    if not state:
        raise HTTPException(404, "대화를 찾을 수 없어요.")
    seq_of = {n["id"]: n["seq"] for n in state["nodes"]}
    turns = []
    for n in state["nodes"]:
        if not n["answer"]:
            continue
        edges = [e for e in state["edges"] if e["target_id"] == n["id"]]
        primary = next((e for e in edges if e["kind"] == "primary"), None)
        turns.append({
            "q": n["question"],
            "a": n["answer"],
            "title": n["title"],
            "summary": n["summary"],
            "quote": {"from": seq_of.get(n["quote_node_id"]), "text": n["quote_text"]} if n["quote_text"] else None,
            "parent": seq_of.get(primary["source_id"], 0) if primary else None,
            "relation": primary["relation"] if primary else None,
            "refs": [seq_of[e["source_id"]] for e in edges if e["kind"] == "ref" and e["source_id"] in seq_of],
            "origin": primary["origin"] if primary else None,
            "status": primary["status"] if primary else None,
            "confidence": primary["confidence"] if primary else None,
        })
    return {"conversations": [{"title": state["session"]["title"], "turns": turns}]}


# ── 빌드된 프론트엔드 제공 (npm run build 후) ──
class FrontendFiles(StaticFiles):
    """index.html 은 캐시하지 않게 해서, 다시 빌드하면 브라우저가 바로 새 화면을 받게 한다."""

    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        if response.media_type and response.media_type.startswith("text/html"):
            response.headers["Cache-Control"] = "no-cache"
        return response


if config.FRONTEND_DIST.exists():
    app.mount("/", FrontendFiles(directory=config.FRONTEND_DIST, html=True), name="frontend")

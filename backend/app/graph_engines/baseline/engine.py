"""Input adapters sharing the preserved local-Judge/AI-link decision core."""
from __future__ import annotations

import json
import time
from collections.abc import Mapping

from ... import config, llm, textutil
from ..interface import EngineRequest, Turn
from ..validation import validate_result
from . import core

UNKNOWN_USAGE = {"input_tokens": None, "output_tokens": None, "cached_input_tokens": None, "reasoning_tokens": None}


def select_history(history, budget=12000):
    """Identical newest-first budget, including the oversized latest-turn exception."""
    selected = []
    for row in reversed(history):
        size = len(row["question"]) + len(row["answer"]) + len(row.get("quote_text") or "")
        if selected and size > budget:
            break
        selected.append(row)
        budget -= size
    return list(reversed(selected))


def normalize_metadata(value):
    if not isinstance(value, Mapping):
        raise ValueError("metadata_not_object")
    if "answer" in value:
        raise ValueError("replay_metadata_contains_answer")
    title, summary, link = value.get("title", ""), value.get("summary", ""), value.get("link")
    if type(title) is not str or type(summary) is not str:
        raise ValueError("metadata_text_type")
    if link is not None:
        if not isinstance(link, Mapping) or type(link.get("parent")) is not int:
            raise ValueError("metadata_parent_type")
        refs = link.get("refs", ())
        if not isinstance(refs, (tuple, list)) or any(type(n) is not int for n in refs):
            raise ValueError("metadata_refs_type")
        if link.get("relation") is not None and type(link["relation"]) is not str:
            raise ValueError("metadata_relation_type")
        # StreamCleaner limits marker text to 60 characters before parse_link.
        relation = llm.RELATION_NAMES.get(link.get("relation"), link.get("relation") or "")
        marker = ", ".join([str(link["parent"]), relation] + [str(n) for n in refs])
        link = llm.parse_link(marker[:llm.StreamCleaner.LIMITS["link"]])
    return {"title": title.strip().strip("\"'“”").strip()[:40],
            "summary": summary.strip().strip("\"'“”").strip()[:120], "link": link}


class BaselineEngine:
    engine_id = "baseline_openai_replay"

    def __init__(self, *, local_judge=None, metadata_provider=None, offline=False, mode="model", load_error=None):
        self.local_judge = local_judge
        self.metadata_provider = metadata_provider
        self.offline = offline
        self.mode = mode
        if mode == "baseline":
            self.engine_id = "legacy_b0"
        self.load_error = load_error
        self.metadata_by_turn = {}
        self._session_id = None
        self._embeddings = {}
        self.last_decision = None

    def _session(self, request):
        if self._session_id is None:
            self._session_id = request.session_id
        elif self._session_id != request.session_id:
            raise ValueError("engine instance belongs to a different session")

    def _result(self, request, node, cands, id_to_turn, *, preliminary=None, usage=None):
        decision = core.decide(node, cands, local_judge=self.local_judge, mode=self.mode,
                               load_error=self.load_error, preliminary=preliminary)
        self.last_decision = decision
        primary = "ROOT" if decision.parent_id is None else id_to_turn.get(decision.parent_id, str(decision.parent_id))
        refs = [id_to_turn.get(ref, str(ref)) for ref, _ in decision.refs]
        ai_link = json.loads(node["ai_link"]) if node.get("ai_link") else None
        invalid_ai_number = bool(ai_link and decision.origin != "quote" and ai_link["parent"] != 0
                                 and ai_link["parent"] not in {c["seq"] for c in cands})
        # Preserve raw auxiliary order/roles. Union duplicates only at the legacy
        # primary/ref representation boundary, not as structural output repair.
        parents = list(dict.fromkeys([primary] + refs))
        result = {
            "session_id": request.session_id, "turn_id": request.turn_id, "engine_id": self.engine_id,
            "status": "resolved", "parents": parents, "review_required": decision.status == "review",
            "diagnostics": {"legacy_status": decision.status, "primary_parent": primary,
                "reference_parents": refs, "relation": decision.relation, "origin": decision.origin,
                "confidence": decision.confidence, "validation_issues": [],
                "fallback": decision.detail.get("fallback") or ("invalid_ai_parent_number" if invalid_ai_number else None),
                "algorithm_fallback": "invalid_ai_parent_number" if invalid_ai_number else None,
                "degraded": bool(decision.detail.get("degraded")),
                "error_category": decision.detail.get("error_category"), "metadata_mode": request.metadata_mode,
                "local_mode": "offline_stub" if self.offline else self.mode, "core": "baseline.core.decide"},
            "usage": dict(usage or UNKNOWN_USAGE), "timing": {"graph_seconds": decision.ms / 1000},
        }
        issues = validate_result(result, request)
        result["diagnostics"]["validation_issues"] = issues
        result["diagnostics"]["comparison_eligible"] = not self.offline and self.mode != "baseline" and not result["diagnostics"]["degraded"] and not issues
        parent_seq = next((c["seq"] for c in cands if c["id"] == decision.parent_id), 0)
        parent = next((c for c in cands if c["id"] == decision.parent_id), None)
        title = (node.get("title") or "").strip() or textutil.fallback_title(node["question"], parent.get("title") if parent else None, decision.relation, node.get("quote_text"))
        self.metadata_by_turn[request.turn_id] = {"title": title[:60],
            "summary": ((node.get("summary") or "").strip() or textutil.first_sentence(node["answer"]))[:120],
            "parent_seq": parent_seq if not issues else None, "relation": decision.relation if not issues else None}
        return result

    def _error(self, request, category, started, exc=None, usage=None):
        self.metadata_by_turn[request.turn_id] = {"title": "", "summary": "", "parent_seq": None, "relation": None}
        return {"session_id": request.session_id, "turn_id": request.turn_id, "engine_id": self.engine_id,
                "status": "error", "parents": [], "review_required": False,
                "diagnostics": {"error_category": category, "raw_response_status": getattr(exc, "status", getattr(exc, "category", None)),
                    "validation_issues": [], "fallback": None, "degraded": False, "metadata_mode": request.metadata_mode},
                "usage": dict(usage or getattr(exc, "usage", None) or UNKNOWN_USAGE),
                "timing": {"graph_seconds": time.perf_counter() - started}}

    async def predict(self, request: EngineRequest) -> dict:
        started = time.perf_counter()
        self._session(request)
        by_turn = {turn.turn_id: i for i, turn in enumerate(request.prefix, 1)}
        id_to_turn = {i: turn for turn, i in by_turn.items()}
        previous = {row["turn_id"]: row for row in request.previous_graph if row.get("session_id") == request.session_id}
        cands, history = [], []
        for turn in request.prefix:
            if not turn.answer:
                continue  # original DB candidate/history query excludes empty answers
            seq = by_turn[turn.turn_id]
            meta = self.metadata_by_turn.get(turn.turn_id, {})
            row = {"id": seq, "seq": seq, "session_id": request.session_id,
                   "question": turn.question, "answer": turn.answer,
                   "title": meta.get("title", turn.title), "summary": meta.get("summary", turn.summary)}
            if turn.turn_id in self._embeddings:
                row["_q"], row["_a"] = self._embeddings[turn.turn_id]
            cands.append(row)
            pred = previous.get(turn.turn_id, {})
            diag = pred.get("diagnostics", {})
            chosen = list(pred.get("runtime_parents", pred.get("parents", ())))
            valid = pred.get("status") == "resolved" and not diag.get("validation_issues") and chosen
            primary = diag.get("primary_parent", chosen[0] if chosen else None)
            parent_seq = (0 if primary == "ROOT" else by_turn.get(primary)) if valid else None
            history.append({**row, "parent_seq": parent_seq,
                            "relation": diag.get("relation", meta.get("relation")) if valid else None})
        node = {"id": len(request.prefix) + 1, "seq": len(request.prefix) + 1, "session_id": request.session_id,
                "question": request.question, "answer": request.answer, "title": "", "summary": "", "ai_link": ""}
        if request.quote:
            source = request.quote.get("turn_id")
            if source not in by_turn:
                return self._error(request, "invalid_quote_source", started)
            node.update(quote_node_id=by_turn[source], quote_text=request.quote.get("text"),
                        quote_start=request.quote.get("start"), quote_end=request.quote.get("end"))
        usage = UNKNOWN_USAGE
        attempts = getattr(getattr(self.metadata_provider, "__self__", None), "attempts", [])
        attempt_start = len(attempts)
        try:
            if request.metadata is not None:
                raw = request.metadata
            elif request.metadata_mode == "replay":
                if self.metadata_provider is None:
                    return self._error(request, "metadata_provider_not_configured", started)
                messages = llm.build_conversation(select_history(history, config.ANSWER_HISTORY_CHARS),
                                                  node["seq"], request.question, node.get("quote_text"))
                raw = await self.metadata_provider(messages, request.answer)
            else:
                raw = {"title": "", "summary": "", "link": None}
            metadata = normalize_metadata(raw)
            usage = raw.get("usage", UNKNOWN_USAGE)
            node.update(title=metadata["title"], summary=metadata["summary"],
                        ai_link=json.dumps(metadata["link"]) if metadata["link"] is not None else "")
            result = self._result(request, node, cands, id_to_turn, usage=usage)
            for candidate in cands:
                if "_q" in candidate:
                    self._embeddings[id_to_turn[candidate["id"]]] = (candidate["_q"], candidate["_a"])
            if self.last_decision.q_emb is not None:
                self._embeddings[request.turn_id] = (self.last_decision.q_emb, self.last_decision.a_emb)
            result["timing"]["graph_seconds"] = time.perf_counter() - started
            return result
        except Exception as exc:
            if len(attempts) > attempt_start:
                last = attempts[-1]
                usage = {key: last.get(key) for key in UNKNOWN_USAGE}
                usage["attempts"] = [dict(a) for a in attempts[attempt_start:]]
            return self._error(request, getattr(exc, "category", type(exc).__name__), started, exc, usage=usage)

    def decide_service(self, node, cands, *, preliminary=None):
        """DB adapter: metadata already came from the one service answer request."""
        request = EngineRequest(str(node["session_id"]), str(node["id"]), node["question"], node["answer"],
            prefix=tuple(Turn(str(node["session_id"]), str(c["id"]), c["question"], c["answer"], c.get("title", ""), c.get("summary", "")) for c in cands),
            metadata_mode="service")
        started = time.perf_counter()
        self._session(request)
        result = self._result(request, node, cands, {c["id"]: str(c["id"]) for c in cands}, preliminary=preliminary)
        result["timing"]["graph_seconds"] = time.perf_counter() - started
        return result, self.last_decision

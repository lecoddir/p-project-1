"""노드 판단 모델 (경량, LLM 호출 없음).

새 문답이 '중심(새 주제)'과 앞선 문답들 가운데 어디에서 이어졌는지를 확률로 판정한다.

  백본     소형 다국어 문장 임베딩 모델 (ONNX, CPU). 문답마다 한 번만 임베딩해 DB에 저장한다.
  판단 헤드 후보마다 [유사도 차이, 직전 문답 여부, 지시어, 키워드 겹침] 특징에 가중치를 곱하고,
           '중심' 점수와 함께 softmax 해서 확률을 낸다. 가중치는 judge_weights.json 에 있고
           `python -m app.evaluate <라벨 파일> --fit` 으로 다시 학습할 수 있다.
  관계 유형 신호어 + 유형별 예문과의 유사도로 판정한다.

확률이 JUDGE_ACCEPT 이상이면 자동 확정하고, 미만이면 '확인 필요'로 남겨 사용자가 고르게 한다.
"""
from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config, textutil

RELATIONS = ("elaborate", "example", "compare", "correct")
PARENT_FEATURES = ("gap_qq", "gap_qa", "gap_aa", "prev", "prev_deixis", "prev_return", "lex_q", "lex_a")
CENTER_FEATURES = ("bias", "max_sim", "deixis", "return", "newtopic", "short")
RELATION_FEATURES = ("bias", "cue", "proto")
GAP_SCALE = 10.0

# 관계 유형별 예문. 새 질문과 가장 비슷한 예문의 유사도가 관계 판정의 특징이 된다.
PROTOTYPES = {
    "elaborate": [
        "그 부분을 더 자세히 설명해줘", "그게 정확히 무슨 뜻이야?",
        "왜 그렇게 되는지 이해가 안 돼", "이 단계는 어떻게 동작해?",
    ],
    "example": [
        "예시를 하나 들어줘", "구체적인 예제로 보여줘",
        "숫자로 직접 계산해서 보여줘", "실제 사례를 알려줘",
    ],
    "compare": [
        "둘의 차이가 뭐야?", "두 방법을 비교해줘",
        "어떤 게 더 나아?", "공통점과 차이점을 정리해줘",
    ],
    "correct": [
        "그거 틀린 것 같은데?", "아까 설명이 잘못된 거 아니야?",
        "앞에서 한 말이랑 모순되는데?", "그 내용이 맞는지 다시 확인해줘",
    ],
}

DEFAULT_WEIGHTS = {
    "sim_center": 0.86,
    "parent": {"gap_qq": 0.8, "gap_qa": 1.2, "gap_aa": 0.8, "prev": 1.0, "prev_deixis": 1.5,
               "prev_return": -1.5, "lex_q": 2.0, "lex_a": 1.0},
    "center": {"bias": -0.5, "max_sim": -1.5, "deixis": -2.0, "return": -2.0, "newtopic": 2.0, "short": -0.5},
    "relation": {
        "elaborate": {"bias": 1.0, "cue": 0.0, "proto": 0.5},
        "example": {"bias": -0.5, "cue": 3.0, "proto": 0.5},
        "compare": {"bias": -0.5, "cue": 3.0, "proto": 0.5},
        "correct": {"bias": -1.0, "cue": 3.5, "proto": 0.5},
    },
}


# ── 가중치 ──

class Weights:
    def __init__(self, sim_center: float, parent: np.ndarray, center: np.ndarray, relation: np.ndarray,
                 meta: dict | None = None):
        self.sim_center = float(sim_center)
        self.parent = np.asarray(parent, dtype=np.float64)
        self.center = np.asarray(center, dtype=np.float64)
        self.relation = np.asarray(relation, dtype=np.float64)
        self.meta = meta or {}

    @classmethod
    def from_dict(cls, data: dict) -> "Weights":
        merged = copy.deepcopy(DEFAULT_WEIGHTS)
        merged["sim_center"] = data.get("sim_center", merged["sim_center"])
        for group in ("parent", "center"):
            merged[group].update({k: v for k, v in data.get(group, {}).items() if k in merged[group]})
        for r in RELATIONS:
            merged["relation"][r].update(data.get("relation", {}).get(r, {}))
        meta = {k: v for k, v in data.items() if k not in ("sim_center", "parent", "center", "relation")}
        return cls(
            merged["sim_center"],
            [merged["parent"][f] for f in PARENT_FEATURES],
            [merged["center"][f] for f in CENTER_FEATURES],
            [[merged["relation"][r][f] for f in RELATION_FEATURES] for r in RELATIONS],
            meta,
        )

    @classmethod
    def load(cls, path: Path | None = None) -> "Weights":
        path = path or config.JUDGE_WEIGHTS
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        return cls.from_dict(data)

    def to_dict(self) -> dict:
        return {
            **self.meta,
            "sim_center": round(self.sim_center, 4),
            "parent": {f: round(float(v), 4) for f, v in zip(PARENT_FEATURES, self.parent)},
            "center": {f: round(float(v), 4) for f, v in zip(CENTER_FEATURES, self.center)},
            "relation": {
                r: {f: round(float(v), 4) for f, v in zip(RELATION_FEATURES, row)}
                for r, row in zip(RELATIONS, self.relation)
            },
        }


# ── 특징과 점수 ──

@dataclass
class Features:
    parent: np.ndarray    # (후보 수, PARENT_FEATURES)
    center: np.ndarray    # (CENTER_FEATURES,) — max_sim 자리는 원래 유사도 (점수 낼 때 sim_center 적용)
    relation: np.ndarray  # (RELATIONS, RELATION_FEATURES)
    sim: np.ndarray       # (후보 수,) 질문·답변을 합친 유사도
    cue: dict


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max())
    return e / e.sum()


def score(f: Features, w: Weights) -> tuple[np.ndarray, np.ndarray]:
    """([중심, 후보1, 후보2, ...] 확률, 관계 유형 확률)."""
    center = f.center.copy()
    center[1] = GAP_SCALE * (center[1] - w.sim_center)
    z = np.concatenate([[center @ w.center], f.parent @ w.parent])
    zr = (f.relation * w.relation).sum(axis=1)
    return softmax(z), softmax(zr)


def question_text(node: dict) -> str:
    q = (node.get("question") or "").strip()
    quote = node.get("quote_text")
    return f"{q} {quote[:300]}".strip() if quote else q


ANSWER_HEAD_CHARS = 400
SMALL_TALK_CHARS = 80  # 답변이 이보다 짧으면 인사·잡담으로 보고 연결 후보에서 뺀다


def answer_text(node: dict) -> str:
    """답변은 앞부분만 쓴다. 주제가 드러나는 곳이고, 스트리밍 도중에도 미리 판단할 수 있다."""
    return textutil.plain_text(node.get("answer") or "")[:ANSWER_HEAD_CHARS]


def _keywords(c: dict, part: str) -> set[str]:
    key = "_kw_" + part
    if key not in c:
        text = f"{c.get('question', '')} {c.get('title', '')}" if part == "q" else answer_text(c)
        c[key] = textutil.keywords(text)
    return c[key]


def extract(question: str, q_new: np.ndarray, a_new: np.ndarray, q_rel: np.ndarray,
            cands: list[dict], proto: dict[str, np.ndarray]) -> Features:
    """판단 헤드의 입력 특징을 만든다. cands 는 순번 순이고 '_q', '_a' 임베딩을 가져야 한다."""
    cue = textutil.cues(question)
    n = len(cands)
    if n:
        Q = np.stack([c["_q"] for c in cands])
        A = np.stack([c["_a"] for c in cands])
        s_qq, s_qa, s_aa = Q @ q_new, A @ q_new, A @ a_new
        kw = textutil.keywords(question)
        kw_q = [_keywords(c, "q") for c in cands]
        kw_a = [_keywords(c, "a") for c in cands]
        idf = textutil.idf_table([a | b for a, b in zip(kw_q, kw_a)])
        lex_q = np.array([textutil.weighted_overlap(kw, k, idf) for k in kw_q])
        lex_a = np.array([textutil.weighted_overlap(kw, k, idf) for k in kw_a])
        prev = np.zeros(n)
        prev[-1] = 1.0
        parent = np.stack([
            GAP_SCALE * (s_qq - s_qq.max()),
            GAP_SCALE * (s_qa - s_qa.max()),
            GAP_SCALE * (s_aa - s_aa.max()),
            prev,
            prev * float(cue["deixis"]),
            prev * float(cue["return"]),
            lex_q,
            lex_a,
        ], axis=1)
        sim = (s_qq + s_qa + s_aa) / 3
        max_sim = float(sim.max())
    else:
        parent = np.zeros((0, len(PARENT_FEATURES)))
        sim = np.zeros(0)
        max_sim = 0.0
    short = 1.0 if len(question.strip()) <= 15 else 0.0
    center = np.array([1.0, max_sim, float(cue["deixis"]), float(cue["return"]), float(cue["newtopic"]), short])
    proto_sim = np.array([float((proto[r] @ q_rel).max()) for r in RELATIONS])
    relation = np.stack([
        np.ones(len(RELATIONS)),
        np.array([0.0] + [float(cue[r]) for r in RELATIONS[1:]]),
        GAP_SCALE * (proto_sim - proto_sim.max()),
    ], axis=1)
    return Features(parent, center, relation, sim, cue)


# ── 판정 결과 ──

@dataclass
class Decision:
    parent_id: int | None          # None 이면 중심(새 주제)
    relation: str
    origin: str                    # judge | quote | baseline
    status: str                    # ok | review
    confidence: float | None = None
    refs: list = field(default_factory=list)   # [(노드 id, 관계)] 비교 질문의 보조 연결
    evidence: str | None = None
    evidence_start: int | None = None
    evidence_end: int | None = None
    detail: dict = field(default_factory=dict)
    ms: float = 0.0
    q_emb: np.ndarray | None = None
    a_emb: np.ndarray | None = None
    emb_model: str | None = None
    updated: dict = field(default_factory=dict)  # 새로 계산한 후보 임베딩 {id: (q, a)}


def to_blob(v: np.ndarray) -> bytes:
    return np.asarray(v, dtype=np.float32).tobytes()


def from_blob(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype=np.float32).copy()


def baseline_decision(node: dict, cands: list[dict], status: str = "ok", note: str | None = None) -> Decision:
    """기준선: 인용이 있으면 그 출처, 없으면 항상 직전 문답에 연결한다."""
    started = time.perf_counter()
    cue = textutil.cues(node.get("question") or "")
    quote_id = node.get("quote_node_id")
    if quote_id is not None and any(c["id"] == quote_id for c in cands):
        parent_id, origin, status = quote_id, "quote", "ok"
    elif cands:
        parent_id, origin = cands[-1]["id"], "baseline"
    else:
        parent_id, origin, status = None, "baseline", "ok"
    evidence = start = end = None
    if origin == "quote":
        evidence, start, end = node.get("quote_text"), node.get("quote_start"), node.get("quote_end")
    return Decision(
        parent_id=parent_id,
        relation="new_topic" if parent_id is None else textutil.rule_relation(cue),
        origin=origin,
        status=status,
        evidence=evidence,
        evidence_start=start,
        evidence_end=end,
        detail={"mode": "baseline", "note": note or "기준선 규칙: 직전 문답에 연결했어요.",
                "cues": {k: v for k, v in cue.items() if v}},
        ms=(time.perf_counter() - started) * 1000,
    )


# ── 판단 모델 ──

class Judge:
    def __init__(self, *, embedder=None, weights=None):
        if embedder is None:
            from .embedder import Embedder  # explicit test doubles do not import ORT
            embedder = Embedder()
        self.embedder = embedder
        self.weights = weights if weights is not None else Weights.load()
        self.proto = {r: self.embedder.embed(texts) for r, texts in PROTOTYPES.items()}

    def embed_node(self, node: dict) -> tuple[np.ndarray, np.ndarray]:
        q = question_text(node)
        vecs = self.embedder.embed([q, answer_text(node) or q])
        return vecs[0], vecs[1]

    def prepare(self, cands: list[dict]) -> dict:
        """후보 임베딩을 준비한다. 없거나 다른 모델로 만든 것은 다시 계산해서 돌려준다(저장용)."""
        stale = [
            c for c in cands
            if "_q" not in c and (not c.get("q_emb") or c.get("emb_model") != self.embedder.name)
        ]
        updated = {}
        if stale:
            texts = []
            for c in stale:
                q = question_text(c)
                texts += [q, answer_text(c) or q]
            vecs = self.embedder.embed(texts)
            for k, c in enumerate(stale):
                c["_q"], c["_a"] = vecs[2 * k], vecs[2 * k + 1]
                updated[c["id"]] = (c["_q"], c["_a"])
        for c in cands:
            if "_q" not in c:
                c["_q"], c["_a"] = from_blob(c["q_emb"]), from_blob(c["a_emb"])
        return updated

    def features(self, node: dict, cands: list[dict], q_new: np.ndarray, a_new: np.ndarray) -> Features:
        question = (node.get("question") or "").strip()
        # 관계 유형은 사용자가 직접 쓴 질문만 보고 판단한다 (인용문 제외)
        q_rel = self.embedder.embed([question or "-"])[0] if node.get("quote_text") else q_new
        return extract(question, q_new, a_new, q_rel, cands, self.proto)

    def decide(self, node: dict, all_cands: list[dict]) -> Decision:
        started = time.perf_counter()
        updated = self.prepare(all_cands)
        q_new, a_new = self.embed_node(node)
        # "안녕" 같은 인사·잡담 문답은 이어질 출발점이 될 수 없으니 후보에서 뺀다 (인용 출처로는 허용)
        cands = [c for c in all_cands if len(answer_text(c)) >= SMALL_TALK_CHARS or c["id"] == node.get("quote_node_id")]
        f = self.features(node, cands, q_new, a_new)
        p, pr = score(f, self.weights)

        quote_idx = next((i for i, c in enumerate(cands) if c["id"] == node.get("quote_node_id")), None)
        if not cands:
            best, origin, conf = 0, "judge", 1.0
        elif quote_idx is not None:
            best, origin, conf = quote_idx + 1, "quote", 1.0
        else:
            best = int(np.argmax(p))
            origin, conf = "judge", float(p[best])
        status = "ok" if conf >= config.JUDGE_ACCEPT else "review"

        parent = cands[best - 1] if best > 0 else None
        relation = RELATIONS[int(np.argmax(pr))] if parent else "new_topic"
        refs = self._compare_refs(f, cands, best - 1) if parent and relation == "compare" else []

        evidence = start = end = None
        if origin == "quote":
            evidence, start, end = node.get("quote_text"), node.get("quote_start"), node.get("quote_end")
        elif parent:
            evidence = self.evidence_for(parent, node, q_new, a_new)

        order = np.argsort(-p[1:])[:5] if cands else []
        detail = {
            "mode": "model",
            "model": self.embedder.name,
            "center_p": round(float(p[0]), 3),
            "candidates": [
                {"id": cands[i]["id"], "seq": cands[i]["seq"], "p": round(float(p[i + 1]), 3),
                 "sim": round(float(f.sim[i]), 3)}
                for i in order
            ],
            "relation_p": {r: round(float(v), 3) for r, v in zip(RELATIONS, pr)} if parent else None,
            "cues": {k: v for k, v in f.cue.items() if v},
            "accept": config.JUDGE_ACCEPT,
        }
        if not all_cands:
            detail["note"] = "첫 문답이라 중심에 연결했어요."
        elif not cands:
            detail["note"] = "앞선 문답이 인사·잡담뿐이라 새 주제로 연결했어요."
        elif origin == "quote":
            detail["note"] = "붙여넣은 인용문의 출처 답변에 연결했어요."
        ms = (time.perf_counter() - started) * 1000
        detail["ms"] = round(ms, 1)
        return Decision(
            parent_id=parent["id"] if parent else None,
            relation=relation,
            origin=origin,
            status=status,
            confidence=round(conf, 3),
            refs=refs,
            evidence=evidence,
            evidence_start=start,
            evidence_end=end,
            detail=detail,
            ms=ms,
            q_emb=q_new,
            a_emb=a_new,
            emb_model=self.embedder.name,
            updated=updated,
        )

    def _compare_refs(self, f: Features, cands: list[dict], parent_idx: int) -> list:
        """비교 질문이면 부모 말고도 함께 언급된 문답을 보조 연결로 단다 (최대 2개)."""
        lex_q = f.parent[:, PARENT_FEATURES.index("lex_q")]
        picked: list[int] = [
            int(i) for i in np.argsort(-lex_q) if i != parent_idx and lex_q[i] >= 0.2
        ]
        close = [
            int(i) for i in np.argsort(-f.sim)
            if i != parent_idx and i not in picked and f.sim[i] >= f.sim[parent_idx] - 0.01
        ]
        return [(cands[i]["id"], "compare") for i in (picked + close[:1])[:2]]

    def evidence_for(self, parent: dict, node: dict, q_new: np.ndarray, a_new: np.ndarray) -> str | None:
        """부모 답변에서 새 질문과 가장 가까운 문장을 근거 구절로 고른다.

        키워드가 겹치는 문장 4개로 먼저 좁힌 뒤 그것만 임베딩해서, 비용을 수십 ms 안으로 묶는다.
        """
        sents = textutil.evidence_sentences(parent.get("answer") or "")
        if len(sents) <= 1:
            return sents[0] if sents else None
        kw = textutil.keywords(f"{node.get('question', '')} {answer_text(node)[:300]}")
        ranked = sorted(range(len(sents)), key=lambda i: (-len(textutil.keywords(sents[i]) & kw), i))
        shortlist = [sents[i] for i in ranked[:4]]
        vecs = self.embedder.embed(shortlist)
        query = q_new + a_new
        query = query / (np.linalg.norm(query) + 1e-12)
        return shortlist[int(np.argmax(vecs @ query))]

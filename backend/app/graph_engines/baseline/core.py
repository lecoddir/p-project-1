"""Preserved B0/local Judge plus answer-link combination, with no DB/API dependency."""
from __future__ import annotations
import dataclasses
import json
from ... import judge as judge_mod
from ... import textutil
RELATIONS = set(textutil.RELATION_LABELS)
LINK_DISAGREE_P = 0.7


def run_local(node, cands, *, local_judge=None, mode="model", load_error=None):
    if mode == "baseline":
        return judge_mod.baseline_decision(node, cands)
    if local_judge is None:
        decision = judge_mod.baseline_decision(node, cands, status="review", note="판단 모델 미준비로 직전 문답 규칙을 사용했어요.")
        decision.detail.update(degraded=True, fallback="b0_model_unavailable", error_category=load_error or "model_unavailable")
        return decision
    try:
        return local_judge.decide(node, cands)
    except Exception as exc:
        decision = judge_mod.baseline_decision(node, cands, status="review", note="판단 모델 오류로 직전 문답 규칙을 사용했어요.")
        decision.detail.update(degraded=True, fallback="b0_execution_error", error_category=type(exc).__name__)
        return decision


def decide(node, cands, *, local_judge=None, mode="model", load_error=None, preliminary=None):
    decision = preliminary if preliminary is not None else run_local(node, cands, local_judge=local_judge, mode=mode, load_error=load_error)
    return apply_answer_link(decision, node, cands, judge=local_judge)


def apply_answer_link(decision: judge_mod.Decision, node: dict, cands: list[dict], judge=None) -> judge_mod.Decision:
    """답변 AI가 [[연결]] 표시로 알려 준 출발점을 쓰고, 판단 모델은 그것을 검증한다.

    답변 AI는 대화를 읽고 답한 당사자라 어느 문답을 이어받았는지 가장 잘 안다
    (샘플 평가: 판단 모델 77.8%, Claude 88.9%). 판단 모델이 다른 문답을 높은 확률로 고르면 '확인 필요'로 남긴다.
    """
    link = json.loads(node["ai_link"]) if node.get("ai_link") else None
    if not link or decision.origin == "quote":
        return decision
    by_seq = {c["seq"]: c for c in cands}
    seq_of = {c["id"]: c["seq"] for c in cands}
    parent_seq = link["parent"]
    if parent_seq != 0 and parent_seq not in by_seq:
        return decision  # 없는 번호를 말하면 판단 모델 결과를 그대로 쓴다
    parent = by_seq.get(parent_seq)
    parent_id = parent["id"] if parent else None

    if parent is None:
        relation = "new_topic"
    else:
        # 신호어가 분명하면 규칙을, 아니면 답변 AI가 고른 관계를 쓴다
        rule = textutil.rule_relation(textutil.cues(node["question"]))
        ai_relation = link.get("relation")
        relation = rule if rule != "elaborate" else (ai_relation if ai_relation in RELATIONS - {"new_topic"} else rule)

    agree = decision.parent_id == parent_id
    strong_other = decision.origin == "judge" and (decision.confidence or 0) >= LINK_DISAGREE_P
    status = "review" if not agree and strong_other else "ok"

    refs = []
    if parent is not None:
        refs = [(by_seq[s]["id"], relation) for s in link.get("refs", []) if s in by_seq and s != parent_seq][:3]
        if not refs and agree and relation == "compare":
            refs = decision.refs

    evidence = decision.evidence if agree else None
    if not agree and parent is not None and judge is not None and decision.q_emb is not None:
        evidence = judge.evidence_for(parent, node, decision.q_emb, decision.a_emb)

    probs = {c["id"]: c["p"] for c in decision.detail.get("candidates", [])}
    judge_label = "중심(새 주제)" if decision.parent_id is None else f"#{seq_of.get(decision.parent_id)}"
    ai_label = "중심(새 주제)" if parent is None else f"#{parent_seq}"
    if agree:
        note = f"답변 AI와 판단 모델이 같은 출발점({ai_label})을 골랐어요."
    elif status == "review":
        note = f"답변 AI는 {ai_label}, 판단 모델은 {judge_label}(확률 {decision.confidence:.0%})을 골라 확인이 필요해요."
    else:
        note = f"답변 AI가 알려 준 출발점({ai_label})이에요. 판단 모델은 {judge_label}을 골랐지만 확신이 낮았어요."
    detail = {**decision.detail, "note": note, "answer_link": link}
    return dataclasses.replace(
        decision,
        parent_id=parent_id,
        relation=relation,
        origin="answer_ai",
        status=status,
        confidence=decision.detail.get("center_p") if parent is None else probs.get(parent_id),
        refs=refs,
        evidence=evidence,
        evidence_start=None,
        evidence_end=None,
        detail=detail,
    )


"""비교 실험용 LLM 판단기 (Claude Haiku 5.5).

평가 스크립트(`python -m app.evaluate ... --llm`)에서만 쓴다. 앱의 노드 판단에는 LLM을 쓰지 않는다.
경량 판단 모델과 정확도·속도·비용을 나란히 비교하려는 용도다.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass

import anthropic

MODEL = "claude-haiku-5-5"
# 달러 / 100만 토큰 (프롬프트 10만 토큰 이하 요금, 2026-10 기준)
PRICE_INPUT, PRICE_OUTPUT = 0.10, 0.50

SYSTEM = """너는 학습용 AI 대화에서 문답 사이의 연결을 판정한다.
새 질문이 앞선 문답 중 어느 것에서 직접 이어졌는지(부모)와 관계 유형을 고른다.
- parent: 새 질문의 출발점이 된 이전 문답 번호. 앞선 문답과 이어지지 않는 새 주제면 0.
- relation: elaborate(추가 설명), example(예시 요청), compare(비교), correct(정정), new_topic(새 주제, parent가 0일 때만)."""

SCHEMA = {
    "type": "object",
    "properties": {
        "parent": {"type": "integer"},
        "relation": {"type": "string", "enum": ["new_topic", "elaborate", "example", "compare", "correct"]},
    },
    "required": ["parent", "relation"],
    "additionalProperties": False,
}


@dataclass
class LlmVerdict:
    parent: int          # 판정 실패면 -1
    relation: str
    seconds: float
    input_tokens: int
    output_tokens: int


class LlmJudge:
    def __init__(self, model: str = MODEL):
        self.client = anthropic.Anthropic()
        self.model = model

    def judge(self, question: str, answer_head: str, candidates: list[tuple[int, str, str]]) -> LlmVerdict:
        """candidates: (순번, 질문, 답변 앞부분) 목록."""
        history = "\n\n".join(f"[{seq}] 질문: {q}\n답변 앞부분: {a}" for seq, q, a in candidates)
        prompt = f"이전 문답:\n\n{history}\n\n새 질문: {question}\n새 답변 앞부분: {answer_head}"
        started = time.perf_counter()
        response = self.client.messages.create(
            model=self.model,
            max_tokens=2048,
            system=SYSTEM,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
        )
        seconds = time.perf_counter() - started
        parent, relation = -1, "elaborate"
        if response.stop_reason not in ("refusal", "max_tokens"):
            text = next((b.text for b in response.content if b.type == "text"), "")
            try:
                data = json.loads(text)
                parent, relation = int(data["parent"]), str(data["relation"])
            except (ValueError, KeyError, TypeError):
                pass  # 판정 실패는 오답으로 센다
        return LlmVerdict(parent, relation, seconds, response.usage.input_tokens, response.usage.output_tokens)

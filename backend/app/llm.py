"""답변 생성의 공통 부분: 프롬프트, 대화 구성, 제공자 선택, 숨김 표시 걸러내기.

제공자별 호출은 따로 둔다.
  answer_claude.py  Claude (Anthropic SDK) — 기존 선택 제공자
  answer_openai.py  공식 OpenAI Responses API — 기본, gpt-6-luna
가짜 답변은 명시적으로 선택한 테스트 모드에서만 낸다.
"""
from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator

from . import config

SYSTEM_PROMPT = """너는 사용자의 공부를 돕는 친절하고 정확한 튜터다.
- 한국어로 답한다. 핵심부터 설명하고, 필요할 때만 목록·표·예시를 쓴다.
- 마크다운을 쓰고, 수식은 $...$ (문장 안) 또는 $$...$$ (별도 줄)로 쓴다.
- 사용자가 이전 답변을 인용하면(> 로 시작하는 줄) 그 부분을 중심으로 답한다.
- 사용자 메시지 앞의 [문답 #번호]는 대화 지도의 노드 번호다. 답변 본문에서는 이 번호를 언급하지 않는다.
- 답변을 모두 쓴 뒤 마지막 줄에 아래 세 표시를 한 번씩 붙인다. 이 줄은 화면에 보이지 않고 대화 지도를 만드는 데 쓰인다.
  [[제목: 이 문답을 가리키는 15자 이내 제목]] [[요약: 이 답변의 핵심을 담은 한 문장, 50자 이내]] [[연결: 번호, 관계]]
- [[연결]]의 번호는 이번 질문이 직접 이어받은 이전 문답의 번호다. 앞선 문답과 상관없는 새 공부 주제면 0이다. 인사나 잡담 뒤에 처음 꺼낸 공부 주제도 0이다.
- [[연결]]의 관계는 추가 설명, 예시 요청, 비교, 정정, 새 주제 중 하나다. 번호가 0이면 새 주제다.
- 비교처럼 여러 이전 문답을 함께 다뤘으면 나머지 번호를 뒤에 덧붙인다. 예: [[연결: 5, 비교, 2]]"""

# [[연결]] 표시의 관계 이름 → 내부 관계 키
LINK_RELATIONS = {"추가설명": "elaborate", "예시요청": "example", "예시": "example", "비교": "compare",
                  "정정": "correct", "새주제": "new_topic"}


def provider_label() -> str:
    if config.ANSWER_MOCK:
        return "테스트용 가짜 답변"
    if config.ANSWER_PROVIDER == "anthropic":
        return f"Claude ({config.ANSWER_MODEL})"
    return config.ANSWER_MODEL


def format_user(question: str, quote: str | None) -> str:
    if not quote:
        return question
    quoted = "\n".join("> " + line for line in quote.strip().splitlines())
    return f"이전 답변에서 인용:\n{quoted}\n\n{question}"


RELATION_NAMES = {"elaborate": "추가 설명", "example": "예시 요청", "compare": "비교", "correct": "정정",
                  "new_topic": "새 주제"}


def _markers(h: dict) -> str:
    """이전 답변에도 숨김 표시를 남겨 두어야 모델이 형식을 계속 지킨다. 연결은 지금 지도에 있는 값을 쓴다."""
    parts = []
    if h.get("title"):
        parts.append(f"[[제목: {h['title']}]]")
    if h.get("summary"):
        parts.append(f"[[요약: {h['summary']}]]")
    if h.get("parent_seq") is not None and h.get("relation"):
        parts.append(f"[[연결: {h['parent_seq']}, {RELATION_NAMES.get(h['relation'], '추가 설명')}]]")
    return "\n\n" + " ".join(parts) if parts else ""


def build_conversation(history: list[dict], seq: int, question: str, quote: str | None, *, include_links=True) -> list[dict]:
    """이전 문답과 새 질문을 user/assistant 메시지로 만든다. 시스템 프롬프트는 따로 보낸다.

    사용자 메시지마다 [문답 #번호]를 붙여, 답변 모델이 어느 문답에서 이어졌는지 번호로 알려 줄 수 있게 한다.
    """
    messages = []
    for h in history:
        messages.append({"role": "user", "content": f"[문답 #{h['seq']}] " + format_user(h["question"], h.get("quote_text"))})
        messages.append({"role": "assistant", "content": h["answer"] + (_markers(h) if include_links else "")})
    messages.append({"role": "user", "content": f"[문답 #{seq}] " + format_user(question, quote)})
    return messages


def parse_link(raw: str | None) -> dict | None:
    """'5, 비교, 2' 같은 [[연결]] 표시 → {"parent": 5, "relation": "compare", "refs": [2]}. 못 읽으면 None."""
    if not raw:
        return None
    parts = [p.strip() for p in re.split(r"[,，]", raw) if p.strip()]
    first = re.search(r"\d+", parts[0]) if parts else None
    if not first:
        return None
    relation, refs = None, []
    for part in parts[1:]:
        key = LINK_RELATIONS.get(re.sub(r"\s+", "", part))
        if key and relation is None:
            relation = key
        else:
            refs += [int(n) for n in re.findall(r"\d+", part)]
    return {"parent": int(first.group()), "relation": relation, "refs": refs}


async def stream_answer(messages: list[dict]) -> AsyncIterator[str]:
    if config.ANSWER_MOCK:
        pieces = _mock_stream(messages[-1]["content"])
    elif config.ANSWER_PROVIDER == "anthropic":
        from . import answer_claude

        pieces = answer_claude.stream(SYSTEM_PROMPT, messages)
    else:
        from . import answer_openai

        pieces = answer_openai.stream(SYSTEM_PROMPT, messages)
    async for piece in pieces:
        yield piece


async def stream_answer_only(messages: list[dict]) -> AsyncIterator[str]:
    """Complete the answer without asking the answer model to choose a graph parent."""
    system = "한국어로 질문에 정확하게 답하세요. 인용이 있으면 그 부분을 설명하세요. 지도 연결을 판단하지 마세요."
    if config.ANSWER_MOCK:
        async for piece in _mock_stream(messages[-1]["content"]):
            yield piece
    elif config.ANSWER_PROVIDER == "anthropic":
        from . import answer_claude
        async for piece in answer_claude.stream(system,messages):
            yield piece
    else:
        from .service_graph import official_answer
        data=await official_answer(messages,system)
        yield data["answer"]
        yield f"[[제목: {data['title']}]][[요약: {data['summary']}]]"


async def _mock_stream(user_text: str) -> AsyncIterator[str]:
    question = user_text.strip().splitlines()[-1][:120]
    key_name = "ANTHROPIC_API_KEY" if config.ANSWER_PROVIDER == "anthropic" else "OPENAI_API_KEY"
    body = (
        "> 명시적으로 선택한 mock 모드의 가짜 답변이에요.\n\n"
        f"**질문:** {question}\n\n"
        f"{question}에 대해 정리하면, 먼저 핵심 개념을 짚고 예시로 확인한 뒤 헷갈리기 쉬운 부분을 살펴보는 순서가 좋아요.\n\n"
        "1. 핵심 개념을 한 문장으로 정리해요.\n"
        "2. 간단한 예시로 동작을 확인해요.\n"
        "3. 자주 하는 실수를 점검해요.\n\n"
        f"[[제목: {question[:15]}]] [[요약: {question[:30]}에 대한 테스트 답변]]"
    )
    for i in range(0, len(body), 8):
        yield body[i:i + 8]
        await asyncio.sleep(0.01)


def friendly_error(e: Exception) -> str:
    message = None
    try:
        if config.ANSWER_PROVIDER == "anthropic":
            from . import answer_claude

            message = answer_claude.friendly_error(e)
        else:
            from . import answer_openai

            message = answer_openai.friendly_error(e)
    except ImportError:
        pass
    return message or "답변 생성 중 오류가 발생했습니다. 실행 기록의 오류 분류를 확인해 주세요."


def _partial_suffix(text: str, marker: str) -> int:
    """text 끝이 marker 의 앞부분과 겹치는 길이 (마커가 청크 경계에서 잘린 경우 대비)."""
    for k in range(min(len(marker) - 1, len(text)), 0, -1):
        if text.endswith(marker[:k]):
            return k
    return 0


class StreamCleaner:
    """스트리밍 답변에서 <think>…</think> 와 [[제목: …]], [[요약: …]] 표시를 걸러내고 값을 모은다."""

    MARKERS = {
        "think": ("<think>", "</think>"),
        "title": ("[[제목:", "]]"),
        "summary": ("[[요약:", "]]"),
        "link": ("[[연결:", "]]"),
    }
    LIMITS = {"title": 40, "summary": 120, "link": 60}

    def __init__(self):
        self.buf = ""
        self.mode = "text"
        self.parts: list[str] = []
        self.captured: dict[str, str] = {}

    @property
    def title(self) -> str | None:
        return self.captured.get("title")

    @property
    def summary(self) -> str | None:
        return self.captured.get("summary")

    @property
    def link(self) -> dict | None:
        return parse_link(self.captured.get("link"))

    def feed(self, chunk: str) -> str:
        self.buf += chunk
        out: list[str] = []
        while self.buf:
            if self.mode == "text":
                hits = [(self.buf.find(o), m) for m, (o, _) in self.MARKERS.items() if o in self.buf]
                if hits:
                    i, mode = min(hits)
                    out.append(self.buf[:i])
                    self.buf = self.buf[i + len(self.MARKERS[mode][0]):]
                    self.mode = mode
                    continue
                keep = max(_partial_suffix(self.buf, o) for o, _ in self.MARKERS.values())
                out.append(self.buf[: len(self.buf) - keep])
                self.buf = self.buf[len(self.buf) - keep:]
                break
            close = self.MARKERS[self.mode][1]
            j = self.buf.find(close)
            if j < 0:
                keep = _partial_suffix(self.buf, close)
                if self.mode != "think":
                    self.parts.append(self.buf[: len(self.buf) - keep])
                self.buf = self.buf[len(self.buf) - keep:]
                break
            if self.mode != "think":
                self.parts.append(self.buf[:j])
                self._capture()
            self.buf = self.buf[j + len(close):]
            self.mode = "text"
        return "".join(out)

    def finish(self) -> str:
        rest = self.buf if self.mode == "text" else ""
        if self.mode not in ("text", "think"):
            self.parts.append(self.buf)
            self._capture()
        self.buf = ""
        return rest

    def _capture(self) -> None:
        value = "".join(self.parts).strip().strip("\"'“”").strip()
        if value:
            self.captured[self.mode] = value[: self.LIMITS[self.mode]]
        self.parts = []

"""답변 생성: Claude (Anthropic 공식 SDK). 기본 모델은 claude-haiku-5-5.

API 키는 SDK가 ANTHROPIC_API_KEY 환경 변수(backend/.env)에서 직접 읽는다.
"""
from __future__ import annotations

from collections.abc import AsyncIterator

import anthropic

from . import config

_client: anthropic.AsyncAnthropic | None = None


def _get_client() -> anthropic.AsyncAnthropic:
    global _client
    if _client is None:
        _client = anthropic.AsyncAnthropic()
    return _client


class Refusal(Exception):
    """Claude의 안전 정책에 걸려 답변이 거절된 경우."""

    def __init__(self, category: str | None):
        super().__init__(category or "refusal")
        self.category = category


async def stream(system: str, messages: list[dict]) -> AsyncIterator[str]:
    async with _get_client().messages.stream(
        model=config.ANSWER_MODEL,
        max_tokens=config.ANSWER_MAX_TOKENS,
        system=system,
        messages=messages,
        # 생각하는 양. Haiku 5.5는 기본값이 medium이고, low가 가장 빠르다
        output_config={"effort": config.ANSWER_EFFORT},
        # 시스템 프롬프트와 이전 대화가 매번 같으므로, 앞부분을 캐시해 비용과 지연을 줄인다
        cache_control={"type": "ephemeral"},
    ) as response:
        async for text in response.text_stream:
            yield text
        final = await response.get_final_message()
    if final.stop_reason == "refusal":
        details = getattr(final, "stop_details", None)
        raise Refusal(getattr(details, "category", None))
    if final.stop_reason == "max_tokens":
        yield "\n\n_(답변이 길어 여기서 잘렸어요.)_"


def friendly_error(e: Exception) -> str | None:
    if isinstance(e, Refusal):
        return "이 질문은 Claude의 안전 정책에 걸려 답변이 거절됐어요. 질문을 바꿔서 다시 시도해 보세요."
    if isinstance(e, anthropic.AuthenticationError):
        return "Claude API 키가 올바르지 않아요. backend/.env 의 ANTHROPIC_API_KEY를 확인하세요."
    if isinstance(e, anthropic.PermissionDeniedError):
        return f"이 API 키로는 '{config.ANSWER_MODEL}' 모델을 쓸 수 없어요."
    if isinstance(e, anthropic.NotFoundError):
        return f"모델 '{config.ANSWER_MODEL}'을(를) 찾을 수 없어요. backend/.env 의 ANSWER_MODEL을 확인하세요."
    if isinstance(e, anthropic.RateLimitError):
        return "Claude API 요청 한도를 넘었어요. 잠시 후 다시 시도하세요."
    if isinstance(e, anthropic.BadRequestError):
        if "credit" in str(e.message).lower():
            return "Claude API 크레딧이 부족해요. Claude Console에서 잔액을 확인하세요."
        return f"Claude API가 요청을 거부했어요: {e.message}"
    if isinstance(e, anthropic.APIStatusError):
        if e.status_code >= 500:
            return f"Claude API 서버 오류예요 ({e.status_code}). 잠시 후 다시 시도하세요."
        return f"Claude API 오류 ({e.status_code}): {e.message}"
    if isinstance(e, anthropic.APIConnectionError):
        return "Claude API 서버에 연결할 수 없어요. 인터넷 연결을 확인하세요."
    return None

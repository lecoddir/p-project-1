"""공식 Responses 서비스 어댑터. 검증 전 JSON 조각/메타데이터를 화면에 내보내지 않는다."""
from __future__ import annotations

from collections.abc import AsyncIterator

from contextlib import contextmanager
from contextvars import ContextVar
from .providers.openai_client import OpenAIClient, Settings

_injected = ContextVar("openai_service_client", default=None)
_last_usage = ContextVar("openai_service_usage", default=None)


@contextmanager
def use_client(client):
    token = _injected.set(client)
    try:
        yield
    finally:
        _injected.reset(token)


def last_usage():
    return _last_usage.get()


async def stream(system: str, messages: list[dict]) -> AsyncIterator[str]:
    client = _injected.get()
    owned = client is None
    from . import config
    service_route = owned and config.SERVICE_RELATION_TRANSPORT == "openai" and config.APP_MODE == "service"
    if owned and not service_route:
        client = OpenAIClient(Settings.from_env())
    try:
        if service_route:
            from .service_graph import official_answer
            result = await official_answer(messages,system,baseline=True)
        else:
            result = await client.service_answer(system, messages)
        _last_usage.set(result["usage"])
        body = result["answer"].strip()
        for index in range(0, len(body), 64):
            yield body[index:index + 64]
        link = result["link"]
        relations = {"elaborate": "추가 설명", "example": "예시 요청", "compare": "비교",
                     "correct": "정정", "new_topic": "새 주제"}
        parts = [str(link["parent"])]
        if link["relation"] is not None:
            parts.append(relations[link["relation"]])
        parts.extend(str(x) for x in link["refs"])
        yield f"[[제목: {result['title']}]][[요약: {result['summary']}]][[연결: {', '.join(parts)}]]"
    finally:
        if owned and client is not None:
            await client.close()


def friendly_error(error: Exception) -> str:
    messages = {"missing_credentials": "OpenAI API 인증 설정이 필요합니다.",
                "conflicting_credentials": "OpenAI 인증 설정이 서로 충돌합니다.",
                "authentication": "OpenAI 인증을 확인할 수 없습니다.",
                "permission": "이 요청에 대한 OpenAI 권한이 없습니다.",
                "quota": "OpenAI 사용 가능 한도를 확인해 주세요.",
                "rate_limit": "OpenAI 요청 한도에 도달했습니다.",
                "timeout": "답변 요청의 제한 시간이 지났습니다.",
                "incomplete": "답변이 완료되지 않았습니다.",
                "refusal": "요청에 대한 답변이 제공되지 않았습니다.",
                "live_entrypoint_required": "이번 단계의 실제 호출은 승인된 합성 smoke에서만 실행됩니다."}
    return messages.get(getattr(error, "category", ""), "답변 요청을 완료할 수 없습니다. 설정과 실행 기록을 확인해 주세요.")

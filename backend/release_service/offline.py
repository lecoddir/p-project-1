"""Explicit synthetic provider boundary for local verification. Logs only the call purpose."""
import json
from .policy import require


def record(path, purpose):
    require(purpose in ("answer_only", "evidence", "verification"), "invalid_offline_purpose")
    with (path / "synthetic-calls.txt").open("a", encoding="ascii") as stream:
        stream.write(purpose + "\n")


def synthetic_answers(path):
    from app.providers.service_responses import ServiceResponses

    class LocalAnswer(ServiceResponses):
        async def request(self, purpose, body, remaining):
            require(purpose == "answer_only" and body["model"] == "gpt-6-luna"
                    and body["max_output_tokens"] == 1024 and body["reasoning"] == {"effort":"none"}
                    and body["text"]["format"]["strict"] and not body["store"] and not body["background"],
                    "invalid_answer_contract")
            record(path, purpose)
            value = {"answer":"합성 검사용 답변입니다.", "title":"합성 대화", "summary":"로컬 검증 응답"}
            return {"status":"completed","output":[{"type":"message","content":[
                {"type":"output_text","text":json.dumps(value,ensure_ascii=False)}]}]}

    async def stream(messages):
        provider = LocalAnswer("fake")
        try:
            value = await provider.answer(messages, "한국어로 질문에 정확하게 답하세요. 인용이 있으면 그 부분을 설명하세요. 지도 연결을 판단하지 마세요.")
            yield value["answer"]
            yield f"[[제목: {value['title']}]][[요약: {value['summary']}]]"
        finally:
            await provider.close()
    return stream


def recorded_relations(path):
    from app.providers.service_responses import ServiceResponses

    class LocalRelations(ServiceResponses):
        async def request(self, purpose, body, remaining):
            require(self.mode == "fake" and self.sdk is None, "offline_transport_required")
            record(path, purpose)
            return await super().request(purpose, body, remaining)
    return LocalRelations

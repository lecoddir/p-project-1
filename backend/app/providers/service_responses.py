"""Service-only Responses transport. Configuration and credentials never enter engine RPC."""
import asyncio
import json
import os
import re

from .response_diagnostics import http_details, request_id
from .openai_client import (MODEL, SERVICE_SCHEMA, ProviderError, Settings, classify_error, official_sdk,
                            _plain, _strict_json, usage_fields, validate_metadata)

ANSWER_FIELDS = {k:v for k,v in SERVICE_SCHEMA["properties"].items() if k!="link"}
ANSWER_ONLY = {"type":"object","properties":ANSWER_FIELDS,"required":list(ANSWER_FIELDS),"additionalProperties":False}


class ServiceResponses:
    def __init__(self, mode, *, sdk=None):
        self.mode=mode
        self.sdk=sdk
        self.owned=sdk is None

    async def close(self):
        if self.sdk is not None and self.owned: await self.sdk.close()

    async def request(self,purpose,body,remaining):
        if purpose not in ("evidence","verification","answer_only","baseline_answer"):
            raise ProviderError("invalid_service_purpose")
        if (set(body)!={"model","input","instructions","text","reasoning","store","background","max_output_tokens"}
                or body["model"]!=MODEL or body["reasoning"]!={"effort":"none"} or body["store"] is not False
                or body["background"] is not False or body["text"]["format"].get("strict") is not True
                or not 0<body["max_output_tokens"]<=8192):
            raise ProviderError("unsafe_service_request")
        if self.mode=="fake" and self.sdk is None:
            if purpose not in ("evidence","verification"): raise ProviderError("use_explicit_mock_answer")
            from evaluation.development_replay import fake_response
            result=fake_response(purpose,body)
            current=json.loads(body["input"])["current"]
            # Canned uncertainty for exercising the pending service flow without account traffic.
            if any(phrase in current["user"] for phrase in ("어느 것인지 모르","어느 쪽인지 모르","어느 것을 가리키는지")):
                part=result["output"][0]["content"][0]
                v=json.loads(part["text"])
                if "relation_check" in v:
                    v["relation_check"]="ambiguous"
                else:
                    v.update(decision="ambiguous",direct_refs=[],evidence=[],alternatives=[],
                             missing_context="서로 다른 출처 중 어느 쪽인지 확인이 필요합니다.")
                part["text"]=json.dumps(v,ensure_ascii=False)
            return result
        if self.mode!="openai": raise ProviderError("service_transport_disabled")
        if self.sdk is None:
            self.sdk=official_sdk(Settings.from_env({**os.environ,"ANSWER_MODEL":MODEL}))
        from . import service_smoke
        ledger = os.environ.get("LINKTOMAP_SMOKE_LEDGER")
        if ledger:
            body = {**body, "service_tier":"default"}
        with service_smoke.single_request(ledger):
            attempt = service_smoke.reserve(ledger, purpose, body)
            try:
                obj=await asyncio.wait_for(self.sdk.responses.create(**body),timeout=min(30,remaining))
            except Exception as exc:
                error = classify_error(exc,"POST")
                error.diagnostics = http_details(exc)
                raise error from None
            raw=_plain(obj)
            service_smoke.record(ledger, attempt, usage_fields(raw))
        if not isinstance(raw,dict) or not re.fullmatch(re.escape(MODEL)+r"(?:-[A-Za-z0-9_.-]+)?",str(raw.get("model",""))):
            raise ProviderError("model_mismatch")
        # Only allow completion text and usage through the compute boundary.
        result = {k:raw.get(k) for k in ("status","output","usage")}
        if purpose in ("evidence","verification"):
            result["request_id"] = request_id(getattr(obj,"_request_id",None))
        return result

    async def answer(self,messages,system,*,baseline=False):
        schema=SERVICE_SCHEMA if baseline else ANSWER_ONLY
        body={"model":MODEL,"input":messages,"instructions":system,"text":{"format":{"type":"json_schema",
            "name":"service_answer","strict":True,"schema":schema}},"reasoning":{"effort":"none"},
            "store":False,"background":False,"max_output_tokens":1024}
        raw=await self.request("baseline_answer" if baseline else "answer_only",body,30)
        if raw["status"]!="completed":raise ProviderError("incomplete")
        parts=[p for m in raw["output"] or [] if m.get("type")=="message" for p in m.get("content",[])]
        if len(parts)!=1 or parts[0].get("type")!="output_text":raise ProviderError("refusal")
        try:
            value=_strict_json(parts[0]["text"])
            if not isinstance(value,dict) or set(value)!=set(schema["required"]):raise ValueError()
            validate_metadata(value if baseline else dict(value,link={"parent":0,"relation":None,"refs":[]}),service=True)
        except (ValueError,TypeError,KeyError):
            raise ProviderError("malformed_output") from None
        return {**value,"usage":usage_fields(raw)}

"""Allowlisted HTTP metadata. Never copy error bodies, messages, headers, or supplied input."""
import re
from ..graph_engines.proposed.response_envelope import request_id

CODES = frozenset("""
invalid_request_error invalid_value invalid_type invalid_json invalid_json_schema invalid_schema
schema_validation_error invalid_prompt invalid_model model_not_found unsupported_parameter
unsupported_value unknown_parameter missing_required_parameter context_length_exceeded
rate_limit_exceeded rate_limit_error insufficient_quota billing_hard_limit_reached
server_error internal_server_error authentication_error invalid_api_key permission_denied
access_denied requests tokens api_error invalid_response_format content_policy_violation
""".split())
PARAMS = frozenset("""
model input text format name schema type properties required additionalProperties items anyOf enum
strict output_text instructions reasoning effort max_output_tokens service_tier store background
role content direct_refs evidence decision missing_context alternatives signals ref current_field
current_quote past_field past_quote conditions source_quote condition_key value scope operation
supersedes relation_check prompt_cache_key
""".split())


def http_details(exc):
    raw = getattr(exc, "body", None)
    details = raw.get("error",raw) if isinstance(raw,dict) else {}
    if not isinstance(details,dict):
        details = {}
    result = {"request_id":request_id(getattr(exc,"request_id",None))}
    for field in ("code","type"):
        tag = details.get(field)
        result[field] = tag if isinstance(tag,str) and tag in CODES else "other" if tag is not None else None
    param = details.get("param")
    if isinstance(param,str) and len(param)<=160:
        tokens = re.sub(r"\[\d{1,4}\]","",param).split(".")
        result["param"] = param if all(t in PARAMS for t in tokens) else "other"
    else:
        result["param"] = "other" if param is not None else None
    return result

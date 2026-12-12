"""Extract exactly one relation document from a completed, tool-free Responses result."""
import json
import re
from collections import Counter


class Invalid(ValueError):
    def __init__(self, code, **details):
        super().__init__(code)
        self.details = details


def request_id(value):
    if isinstance(value, str) and re.fullmatch(r"(?:req[-_][A-Za-z0-9_-]{1,90}|[0-9a-fA-F-]{32,36})", value):
        return value
    return None


def _selection(phases):
    if phases["unknown"] or (phases["unphased"] and (phases["final_answer"] or phases["commentary"])):
        return "ambiguous_phase"
    if phases["final_answer"]:
        return "explicit_final"
    if phases["unphased"]:
        return "unphased"
    return "no_final"


def _phase_name(phase):
    if phase is None:
        return "unphased"
    return phase if phase in ("commentary", "final_answer") else "unknown"


def structure(envelope):
    raw = envelope if isinstance(envelope, dict) else {}
    status = raw.get("status")
    items, parts, phases = Counter(), Counter(), Counter()
    output = raw.get("output")
    for item in output if isinstance(output, list) else ():
        item = item if isinstance(item, dict) else {}
        kind = item.get("type")
        items[kind if kind in ("message","reasoning","function_call","web_search_call","custom_tool_call") else "other"] += 1
        if kind == "message":
            phase = item.get("phase")
            phases[_phase_name(phase)] += 1
        for part in item["content"] if isinstance(item.get("content"),list) else ():
            kind = part.get("type") if isinstance(part,dict) else None
            parts[kind if kind in ("output_text","refusal") else "other"] += 1
    return {"status":status if status in ("completed","incomplete","failed","in_progress","cancelled","queued") else "other",
            "output_item_counts":dict(items),"content_counts":dict(parts),"message_phases":dict(phases),
            "selection_mode":_selection(phases),"request_id":request_id(raw.get("request_id"))}


def _unique(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise Invalid("duplicate_json_key")
    return value


def _invalid_constant(_):
    raise Invalid("malformed_json", reason="nonfinite_number")


def extract_object(envelope):
    if not isinstance(envelope,dict) or envelope.get("status") != "completed":
        raise Invalid("response_incomplete", location="status")
    output = envelope.get("output")
    if not isinstance(output,list) or not output:
        raise Invalid("malformed_response_envelope", location="output")
    chunks = []
    phases = Counter()
    for i, item in enumerate(output):
        if not isinstance(item,dict):
            raise Invalid("malformed_response_envelope", item=i)
        if item.get("status") in ("incomplete","in_progress","failed","cancelled","queued"):
            raise Invalid("response_incomplete", item=i)
        if item.get("type")=="reasoning":
            continue
        if item.get("type")!="message" or item.get("role","assistant")!="assistant":
            raise Invalid("unexpected_output_item", item=i)
        if item.get("status","completed")!="completed" or item.get("phase") not in (None,"commentary","final_answer"):
            raise Invalid("malformed_response_envelope", item=i, location="message_metadata")
        phase = _phase_name(item.get("phase"))
        phases[phase] += 1
        if phase == "final_answer" and (item.get("role"), item.get("status")) != ("assistant", "completed"):
            raise Invalid("malformed_response_envelope", item=i, location="final_metadata")
        parts = item.get("content")
        if not isinstance(parts,list) or not parts:
            raise Invalid("malformed_response_envelope", item=i, location="content")
        fragments = []
        for j, part in enumerate(parts):
            if isinstance(part,dict) and part.get("type")=="refusal":
                raise Invalid("response_refused", item=i, content=j)
            if not isinstance(part,dict) or part.get("type")!="output_text" or not isinstance(part.get("text"),str):
                raise Invalid("malformed_response_envelope", item=i, content=j)
            if phase != "commentary":
                fragments.append(part["text"])
        if phase != "commentary":
            chunks.extend(fragments)
    if _selection(phases) == "ambiguous_phase":
        raise Invalid("ambiguous_structured_output", location="message_phases")
    if not chunks:
        raise Invalid("malformed_response_envelope", location="final_text")
    try:
        result = json.loads("".join(chunks), object_pairs_hook=_unique, parse_constant=_invalid_constant)
    except json.JSONDecodeError as exc:
        code = "multiple_json_values" if exc.msg=="Extra data" else "malformed_json"
        raise Invalid(code, location="final_text", offset=exc.pos, line=exc.lineno, column=exc.colno) from None
    if not isinstance(result,dict):
        raise Invalid("invalid_object_fields", location="document")
    return result

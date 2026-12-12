"""Only the controller owns this deterministic, network-free synthetic transport."""
import json
import re

from .dataset_loader import require


def fake_response(stage, body):
    require(stage in ("evidence", "verification") and body["store"] is False and
            body["model"] == "gpt-6-luna" and body["text"]["format"]["strict"], "invalid evidence RPC")
    data = json.loads(body["input"])
    current = data["current"]
    value = {"decision": "independent", "direct_refs": [], "evidence": [], "missing_context": "",
             "alternatives": [], "signals": []}
    # A deliberately limited mock: visible ordinal IDs and unique verbatim quoted spans only.
    mentions = []
    for fld in ("user", "assistant"):
        for match in re.finditer(r'["“「]([^"”」\n]{4,200})["”」]', current[fld]):
            mentions.append((fld, match[1]))
    for t in data["history"]:
        for fld in ("user", "assistant"):
            tid = t["turn_id"]
            if re.search(r"(?<![A-Za-z0-9_])"+re.escape(tid)+r"(?![A-Za-z0-9_])", current[fld]):
                item = (fld, tid, "assistant", t["assistant"][:28])
                break
        else:
            item = next(((fld, q, past, q) for fld, q in mentions for past in ("user","assistant") if q in t[past]), None)
        if item:
            fld, current_quote, past, past_quote = item
            value["direct_refs"].append(t["turn_id"])
            value["evidence"].append({"ref": t["turn_id"], "current_field": fld, "current_quote": current_quote,
                                      "past_field": past, "past_quote": past_quote})
    if value["direct_refs"]:
        value["decision"] = "dependent"
    if "conditions" in body["text"]["format"]["schema"]["properties"]:
        value["conditions"] = []
        # Synthetic exercise convention. Quoted rule is an exact user substring.
        for m in re.finditer(r"조건\[([^]/]+)/([^]]+)\]=([^.;\n]+)", current["user"]):
            key, scope, val = m.groups()
            old = [s["id"] for s in data.get("source_conditions", []) if s["active"] and s["condition_key"] == key and s["scope"] == scope]
            value["conditions"].append({"source_quote": m[0], "condition_key": key, "scope": scope,
                                        "value": val, "operation": "change" if old else "set", "supersedes": old[:1]})
    if body["text"]["format"]["name"] == "source_condition_repair":
        value = {"relation_check":"consistent","conditions":value["conditions"]}
    return {"status": "completed", "output": [{"type": "message", "content": [
        {"type":"output_text","text":json.dumps(value, ensure_ascii=False)}]}], "usage": None}

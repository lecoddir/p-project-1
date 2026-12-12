"""Replayable auxiliary state. Its seal detects corruption, not malicious forgery."""
from collections import deque
import re

from .evidence import Invalid, exact, original, PROMPT_VERSION
from .retrieval import digest, terms

SCHEMA = "linktomap.proposed-state.v1"


ENGINE_VERSION = "2.1.0"


def identity(run_id, request, engine_id, without, model_identity, *, legacy=False):
    if not isinstance(run_id, str) or not run_id:
        raise Invalid("missing_run_identity")
    return {"schema_version": SCHEMA, "run_id": run_id, "session_id": request.session_id,
            "engine_id": engine_id, "engine_version": "1.1.0" if legacy else ENGINE_VERSION,
            "config_hash": digest([engine_id, without, model_identity, "gpt-6-luna", "none",
                                   120000, 8192, 30, 120, 60, 1.2, .75, 8, 12, "policy-3b" if legacy else PROMPT_VERSION])}


def checkpoint(key, turns, graph, index, ledger):
    item = {**key, "last_turn": turns[-1].turn_id, "turn_count": len(turns),
            "prefix_sha256": digest([original(t) for t in turns]), "graph_version": len(graph),
            "graph": graph}
    if key["engine_id"] != "ecp_v1":
        item["index"] = index
    if key["engine_id"] == "gasp_v1":
        item["ledger"] = ledger
    return {**item, "sha256": digest(item)}


def graph_rows(request, engine_id):
    rows = []
    if len(request.previous_graph) != len(request.prefix):
        raise Invalid("incomplete_preceding_graph")
    seen = {"ROOT"}
    for t, r in zip(request.prefix, request.previous_graph):
        if (r.get("session_id"), r.get("engine_id"), r.get("turn_id")) != (request.session_id, engine_id, t.turn_id):
            raise Invalid("foreign_prediction_graph")
        parents = list(r["parents"])
        status = r["status"]
        if (status not in ("resolved","pending","error") or bool(parents) != (status == "resolved")
                or len(parents) != len(set(parents)) or not set(parents) <= seen
                or ("ROOT" in parents and parents != ["ROOT"])):
            raise Invalid("invalid_preceding_graph")
        seen.add(t.turn_id)
        rows.append({"turn_id": t.turn_id, "status": status, "parents": parents})
    return rows


def restore(key, request, previous, index):
    graph = graph_rows(request, key["engine_id"])
    # Development inputs use sequential T01/T02 IDs. Other service IDs rely on the ordered prefix.
    ids = [t.turn_id for t in request.prefix]+[request.turn_id]
    if request.metadata_mode != "service" and any(re.fullmatch(r"T\d+", tid) for tid in ids):
        if any(not re.fullmatch(r"T\d+", tid) or int(tid[1:]) != i for i, tid in enumerate(ids, 1)):
            raise Invalid("out_of_order_turn")
    if "ROOT" in ids:
        raise Invalid("reserved_turn_id")
    if not request.prefix:
        if previous is not None:
            raise Invalid("unexpected_prior_state")
        return graph, []
    if not isinstance(previous, dict) or any(previous.get(k) != v for k, v in key.items()):
        raise Invalid("foreign_state")
    expected = checkpoint(key, request.prefix, graph, index, previous.get("ledger", []))
    if expected != previous:
        raise Invalid("checkpoint_integrity_mismatch")
    return graph, list(previous.get("ledger", []))


def validate_transition(result, request, previous, run_id):
    state = result["next_state"]
    key = {k: state[k] for k in ("schema_version","run_id","session_id","engine_id","engine_version","config_hash")}
    if (key["schema_version"],key["run_id"],key["session_id"],key["engine_id"]) != (
            SCHEMA,run_id,request.session_id,result["engine_id"]) or key["engine_version"]!=ENGINE_VERSION:
        raise Invalid("bad_checkpoint_identity")
    prior = graph_rows(request, result["engine_id"])
    rows = prior + [{"turn_id": request.turn_id, "status": result["status"], "parents": result["parents"]}]
    if previous and any(previous[k] != v for k,v in key.items()):
        raise Invalid("changed_state_identity")
    old = previous.get("ledger", []) if previous else []
    ledger = state.get("ledger", [])
    delta = ledger[len(old):]
    if ledger[:len(old)] != old or (delta and result["diagnostics"].get("condition_status") != "verified"):
        raise Invalid("non_atomic_ledger_transition")
    if delta and add_conditions(old, [condition_input(x) for x in delta], request) != ledger:
        raise Invalid("invalid_condition_transition")
    if checkpoint(key, (*request.prefix, request), rows, state.get("index"), ledger) != state:
        raise Invalid("bad_checkpoint_seal")


def source_candidates(ledger, request):
    words = set(terms(request.question+" "+request.answer))
    retired = {old for item in ledger for old in item["supersedes"]}
    def priority(pair):
        position, item = pair
        overlap = len(words.intersection(terms(" ".join(item[k] for k in ("source_quote","condition_key","value","scope")))))
        return -overlap, item["id"] in retired, -position
    return [dict(item, active=item["id"] not in retired and item["operation"] != "withdraw")
            for _, item in sorted(enumerate(ledger), key=priority)[:8]]


def condition_input(event):
    return {k:event[k] for k in ("source_quote","condition_key","value","scope","operation","supersedes")}


def add_conditions(ledger, items, current):
    prior = {x["id"]: x for x in ledger}
    retired = {cid for event in ledger for cid in event["supersedes"]}
    result = list(ledger)
    observed = set()
    for i, item in enumerate(items, 1):
        if (not exact(item["source_quote"], current.question) or not exact(item["value"], item["source_quote"])
                or not all(item[k].strip() for k in ("condition_key","scope"))):
            raise Invalid("unsupported_user_condition")
        key = (item["source_quote"], item["condition_key"], item["scope"], item["value"])
        if key in observed:
            raise Invalid("duplicate_condition")
        observed.add(key)
        old = item["supersedes"]
        scope = item["scope"].strip().casefold()
        if re.fullmatch(r"(?:(?:적용\s*)?범위\s*)?(?:unknown|unclear|unspecified|불명(?:확)?|미상|모호|미지정|미정|알 수 없음)",scope):
            raise Invalid("ambiguous_condition_scope")
        if scope not in current.question.casefold():
            # A user can name the original turn when changing a previously scoped value.
            named = [prior[cid] for cid in old if cid in prior]
            if not named or not all(re.search(r"(?<![A-Za-z0-9_])"+re.escape(e["source_turn"])+r"(?![A-Za-z0-9_])",
                                              current.question) for e in named):
                raise Invalid("unsubstantiated_condition_scope")
        if item["operation"] in ("change","withdraw") and not old:
            raise Invalid("missing_supersession")
        if len(old) != len(set(old)) or (item["operation"] == "set" and old):
            raise Invalid("invalid_supersession")
        for cid in old:
            old_item = prior.get(cid)
            if not old_item or (old_item["condition_key"], old_item["scope"]) != (item["condition_key"], item["scope"]):
                raise Invalid("incompatible_condition_scope")
            if cid in retired or old_item["operation"] == "withdraw":
                raise Invalid("condition_already_superseded")
        active = [entry for entry in result if entry["id"] not in retired and entry["operation"] != "withdraw"
                  and (entry["condition_key"],entry["scope"]) == (item["condition_key"],item["scope"])]
        if any(entry["value"] != item["value"] and entry["id"] not in old for entry in active):
            raise Invalid("ambiguous_supersession")
        result.append({**item, "id": current.turn_id+"#"+str(i), "source_turn": current.turn_id, "source_field": "user"})
        retired.update(old)
    return result


def expand(ranked, graph, existing):
    seeds = ranked[:6]
    universe = set(graph)
    children = {node: [] for node in graph}
    for child, parents in graph.items():
        for parent in parents:
            if parent in children:
                children[parent].append(child)
    ordered = []
    visited = set(seeds)
    frontier = deque((s, 0) for s in seeds)
    while frontier:
        node, depth = frontier.popleft()
        if depth < 2:
            for parent in graph.get(node, ()):
                if parent in universe and parent not in visited:
                    visited.add(parent)
                    ordered.append(parent)
                    frontier.append((parent, depth+1))
    for seed in seeds:
        ordered.extend(children.get(seed, ()))
    return [tid for tid in dict.fromkeys(ordered) if tid not in existing][:12]

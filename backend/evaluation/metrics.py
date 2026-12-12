"""Raw-edge scoring. No provider, engine, product config, or network imports."""
from collections import Counter
import math
import statistics


def inspect_prediction(row, *, session_id, turn_id, previous_ids):
    if row is None:
        return {"state":"missing","parents":set(),"invalid":False,"issues":[],"review":False,"degraded":False,"valid_resolved":False}
    issues = []
    if not isinstance(row, dict):
        row = {"_parse_error":True}
    parents = row.get("parents")
    parsed = isinstance(parents,list) and all(isinstance(p,str) for p in parents) and not row.get("_parse_error")
    p = set(parents) if parsed else set()
    status = row.get("status")
    state = status if status in ("resolved","pending","error") else "error"
    if not parsed:
        issues.append("parents_parse_error")
        state = "error"
    else:
        if len(parents) != len(p): issues.append("duplicate_parent")
        if "ROOT" in p and len(p)>1: issues.append("root_mixed")
        if p-{"ROOT"}-set(previous_ids): issues.append("nonprevious_or_unknown_parent")
        if status == "resolved" and not p: issues.append("empty_resolved")
        if status in ("pending","error") and p: issues.append("nonempty_unresolved")
    if status not in ("resolved","pending","error"): issues.append("invalid_status")
    if row.get("session_id") != session_id or row.get("turn_id") != turn_id: issues.append("identity_mismatch")
    if type(row.get("review_required")) is not bool: issues.append("review_required_type")
    for field in ("diagnostics","usage","timing"):
        if not isinstance(row.get(field),dict): issues.append(field+"_type")
    diagnostics = row.get("diagnostics") if isinstance(row.get("diagnostics"),dict) else {}
    issues.extend(diagnostics.get("validation_issues",[]) if isinstance(diagnostics.get("validation_issues",[]),list) else ["validation_issues_type"])
    invalid = bool(issues)
    return {"state":state,"parents":p,"invalid":invalid,"issues":sorted(set(issues)),
            "review":row.get("review_required") is True,"degraded":bool(diagnostics.get("degraded") or row.get("degraded")),
            "valid_resolved":not invalid and status=="resolved"}


def score_rows(gold_sessions, predictions):
    """predictions is an iterable of records; duplicate/extra identity blocks scoring."""
    known={(sid,r["turn_id"]) for sid,rows in gold_sessions.items() for r in rows}
    indexed={}
    for p in predictions:
        key=(p.get("session_id"),p.get("turn_id"))
        if key not in known: raise ValueError("prediction outside selected session/turn universe")
        if key in indexed: raise ValueError("duplicate prediction identity")
        indexed[key]=p
    tp=fp=fn=exact=nscored=processed=complete_sessions=0
    root_tp=root_fp=root_fn=0
    states=Counter({k:0 for k in ("resolved","pending","error","missing","review","invalid","degraded")})
    scored_states=Counter(states)
    violations=[]
    for sid,rows in gold_sessions.items():
        previous=[]
        session_complete=True
        for g in rows:
            if type(g.get("score")) is not bool: raise ValueError("gold score must be boolean")
            if g["score"] and (not isinstance(g.get("parents"),list) or not g["parents"]): raise ValueError("scored gold parents missing")
            p=indexed.get((sid,g["turn_id"]))
            info=inspect_prediction(p,session_id=sid,turn_id=g["turn_id"],previous_ids=previous)
            states[info["state"]]+=1
            for flag in ("review","invalid","degraded"):
                states[flag]+=int(info[flag])
            processed+=int(p is not None)
            session_complete &= p is not None
            if info["issues"]:violations.append({"session_id":sid,"turn_id":g["turn_id"],"issues":info["issues"]})
            if g["score"]:
                nscored+=1
                scored_states[info["state"]]+=1
                for flag in ("review","invalid","degraded"):scored_states[flag]+=int(info[flag])
                truth=set(g["parents"])
                raw=info["parents"]
                tp+=len(raw&truth);fp+=len(raw-truth);fn+=len(truth-raw)
                exact+=int(info["valid_resolved"] and raw==truth)
                root_tp+=int("ROOT" in raw&truth);root_fp+=int("ROOT" in raw-truth);root_fn+=int("ROOT" in truth-raw)
            previous.append(g["turn_id"])
        complete_sessions+=int(session_complete)
    n=len(known)
    return {"n_expected":n,"n_scored":nscored,"tp":tp,"fp":fp,"fn":fn,
        "micro_precision":None if not nscored else tp/(tp+fp) if tp+fp else 0.0,
        "micro_recall":None if not nscored else tp/(tp+fn) if tp+fn else 0.0,
        "micro_f1":None if not nscored else 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0,
        "exact_parent_set_matches":exact,"exact_parent_set_accuracy":exact/nscored if nscored else None,
        "states":dict(states),"state_rates":{k:v/n if n else None for k,v in states.items()},
        "scored_states":dict(scored_states),"scored_state_rates":{k:v/nscored if nscored else None for k,v in scored_states.items()},
        "processed_turns":processed,"turn_completion_rate":processed/n if n else None,
        "complete_sessions":complete_sessions,"expected_sessions":len(gold_sessions),
        "session_completion_rate":complete_sessions/len(gold_sessions) if gold_sessions else None,
        "completeness_passed":processed==n,"root_edges":{"tp":root_tp,"fp":root_fp,"fn":root_fn},"violations":violations}


def duration_summary(values, expected):
    known=[float(x) for x in values if isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) and x>=0]
    partial={"n":len(known),"total_seconds":sum(known),"median_seconds":statistics.median(known) if known else None,
             "p95_seconds":sorted(known)[math.ceil(.95*len(known))-1] if known else None,"max_seconds":max(known) if known else None}
    complete=len(known)==expected and len(values)==expected
    return {"status":"complete" if complete else "partial", "n_expected":expected,"n_known":len(known),
            "unknown_count":max(0,expected-len(known)),"total_seconds":partial["total_seconds"] if complete else None,
            "median_seconds":partial["median_seconds"] if complete else None,"p95_seconds":partial["p95_seconds"] if complete else None,
            "max_seconds":partial["max_seconds"] if complete else None,"known_partial":partial}


def usage_summary(predictions, expected, *, measurement_complete=True):
    """Unknown attempts/turns invalidate complete totals; reasoning is never added twice."""
    fields=("input_tokens","output_tokens","cached_input_tokens","reasoning_tokens")
    totals=Counter({f:0 for f in fields});unknown=Counter({f:0 for f in fields})
    attempts=[];unknown_turns=max(0,expected-len(predictions))
    for row in predictions:
        usage=row.get("usage")
        if not isinstance(usage,dict) or not isinstance(usage.get("attempts"),list):
            unknown_turns+=1;continue
        attempts.extend(a if isinstance(a,dict) else {} for a in usage["attempts"])
        unknown_turns+=int(bool(usage.get("unknown_usage")))
    for attempt in attempts:
        for field in fields:
            value=attempt.get(field)
            if type(value) is int and value>=0:totals[field]+=value
            else:unknown[field]+=1
        if type(attempt.get("cached_input_tokens")) is int and type(attempt.get("input_tokens")) is int and attempt["cached_input_tokens"]>attempt["input_tokens"]:
            unknown["cached_input_tokens"]+=1
        if type(attempt.get("reasoning_tokens")) is int and type(attempt.get("output_tokens")) is int and attempt["reasoning_tokens"]>attempt["output_tokens"]:
            unknown["reasoning_tokens"]+=1
    complete=not unknown_turns and not any(unknown.values())
    token_totals={f:totals[f] if complete else None for f in fields}
    known_cost=upper_known=0.0
    unknown_price_attempts=0
    cache_write_known=0
    cache_write_unknown=0
    unsupported_price_attempts=0
    for a in attempts:
        supported=a.get("requested_model")=="gpt-6-luna" and type(a.get("input_tokens")) is int and 0<=a["input_tokens"]<=272_000
        if not supported:unsupported_price_attempts+=1
        base_valid=all(type(a.get(f)) is int and a[f]>=0 for f in fields[:3]) and a["cached_input_tokens"]<=a["input_tokens"]
        if supported and all(type(a.get(f)) is int and a[f]>=0 for f in fields[:2]):
            # An unknown input may be written at the most expensive supported tier.
            upper_known+=(a["input_tokens"]*.25+a["output_tokens"]*.50)/1_000_000
        write=a.get("cache_write_tokens")
        if type(write) is int and write>=0:cache_write_known+=write
        else:cache_write_unknown+=1
        if not supported or not base_valid or type(write) is not int or write<0 or write+a["cached_input_tokens"]>a["input_tokens"]:
            unknown_price_attempts+=1;continue
        if write==0:
            write_cost=0.0
        else:
            short,long=a.get("cache_write_30m_tokens"),a.get("cache_write_12h_tokens")
            if not all(type(x) is int and x>=0 for x in (short,long)) or short+long!=write:
                unknown_price_attempts+=1;continue
            write_cost=short*.125+long*.25
        known_cost+=((a["input_tokens"]-a["cached_input_tokens"]-write)*.10+a["cached_input_tokens"]*.01+write_cost+a["output_tokens"]*.50)/1_000_000
    price_complete=complete and not unknown_price_attempts and measurement_complete
    return {"status":"complete" if complete else "partial","api_attempts":len(attempts),"unknown_usage_turns":unknown_turns,
            "unknown_fields":dict(unknown),"totals":token_totals,"known_partial":dict(totals),
            "total_input_output_tokens":totals["input_tokens"]+totals["output_tokens"] if complete else None,
            "cost_status":"complete" if price_complete else "partial",
            "cost_estimate_usd":known_cost if price_complete else None,"known_partial_cost_estimate_usd":known_cost,
            "unknown_price_attempts":unknown_price_attempts,"unsupported_price_attempts":unsupported_price_attempts,"cache_write_tokens_known_partial":cache_write_known,
            "cache_write_unknown_attempts":cache_write_unknown,"measurement_complete":measurement_complete,
            "upper_estimate_worst_case_cache_write_usd":upper_known if complete and measurement_complete and not unsupported_price_attempts else None,
            "known_attempt_upper_estimate_usd":upper_known,
            "cost_limitations":["Estimate only; not a verified invoice.",
                "Only known attempts are included; missing usage or timing makes the full measured-run cost N/A.",
                "Unknown cache-write volume or retention tier makes exact estimated cost N/A; the observed-attempt upper estimate prices all input at $0.25/M.",
                "Standard GPT-6-Luna input <=272K only; excludes other models, tools, taxes and nonstandard processing tiers."],
            "pricing":{"model":"gpt-6-luna","date":"2026-12-04","tier":"Standard input <=272K",
                "usd_per_million":{"input":.10,"cached_input":.01,"cache_write_30m":.125,"cache_write_12h":.25,"output":.50},"source":"https://developers.openai.com/api/docs/pricing.md"},
            "billing_amount_confirmed":False,"reasoning_tokens_are_output_subset":True}

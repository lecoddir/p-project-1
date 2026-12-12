"""Shared decision core for fixed-answer replay and post-answer service analysis."""
import asyncio
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from . import evidence
from .evidence import Invalid
from .retrieval import LocalE5, Search, candidate_count, digest, explicit_and_quoted
from .state import add_conditions, checkpoint, expand, identity, restore, source_candidates


class TransientTransport(Exception):
    """An explicitly classified, retryable communications failure."""


@dataclass
class Calls:
    semantic: int = 0
    retries: int = 0
    attempts: list = field(default_factory=list)


def unique(*lists):
    return list(dict.fromkeys(x for sequence in lists for x in sequence))


def copied_span(request):
    """An unmarked, distinctive four-word verbatim excerpt can warrant a second reading."""
    spans = list(re.finditer(r"\S+",request.question))
    for first,last in zip(spans,spans[3:]):
        excerpt = request.question[first.start():last.end()].strip(" .,!?")
        if len(excerpt) >= 18 and sum(excerpt in t.question or excerpt in t.answer for t in request.prefix) == 1:
            return True
    return False


def signals(value, failure, explicit, sources, request, quoted=(), initial=True):
    if failure:
        return [failure] if failure in ("quote_mismatch", "invalid_reference_id", "invalid_alternative_sets",
            "reference_evidence_mismatch", "unsupported_user_condition", "incompatible_condition_scope",
            "duplicate_condition", "invalid_supersession", "ambiguous_supersession", "condition_already_superseded") else []
    reasons = list(value["signals"])
    refs = set(value["direct_refs"])
    if initial and explicit and value["decision"] == "independent":
        reasons.append("explicit_root_conflict")
    # This is a request to reread, never a parent assignment. A second
    # independent decision may stand after inspecting a weak linguistic cue.
    if initial and request.prefix and value["decision"] == "independent":
        natural = re.search(r"(?:앞서|아까|방금|그때|처음에?|이전(?:에|의)?|지난번에?|네가|당신이)\s*(?:말|정|쓴|썼|고른|설명|제시|만든|추천|보여|답|문답|질문|표|안내|조건|규칙)|(?:그|위의|앞의)\s*(?:설명|비교|결과|표식|문구|답변|조건|기준)|as (?:before|discussed)|previous (?:answer|example)", request.question, re.I)
        if quoted or copied_span(request):
            reasons.append("quoted_root_conflict")
        elif natural:
            reasons.append("natural_root_conflict")
        elif re.search(r"(?:최초|처음|당초|원래|기존|종전|방금|그때).{0,48}(?:바꾸|바꿔|바뀌|대신|고쳐|고치|변경|수정|취소|철회|유지|적용|이어)|(?:그|앞의|위의)\s*(?:것|값|방식|안|기준|설명|설정)(?:으로|을|를|대로).{0,24}(?:쓰|써|적용|바꿔|고쳐|이어)|(?:change|replace|revise|keep|use)\s+(?:the\s+)?(?:original|previous|earlier)\b", request.question, re.I):
            reasons.append("prior_choice_root_conflict")
    if value["alternatives"] or value["decision"] == "ambiguous":
        reasons.append("source_ambiguity")
    if len(explicit) > 1 and explicit-refs and (initial or value["decision"]=="dependent"):
        reasons.append("missing_joint")
    if initial and any(s["active"] and (s["source_quote"] in request.question or s["value"] in request.question
                            or s["condition_key"] in request.question) and s["source_turn"] not in refs for s in sources):
        # A complete restatement is legitimate. Only activate when the user points back.
        if any(marker in request.question for marker in ("앞서", "이전", "그때", "기존 조건", "as before")):
            reasons.append("missing_condition")
    return unique(reasons)


class EvidenceEngine:
    def __init__(self, engine_id, without, transport, retrieval):
        self.engine_id = engine_id
        self.without = without
        self.transport = transport
        self.search = None
        self.bound = None
        if engine_id != "ecp_v1":
            self.search = Search(retrieval or LocalE5(dense=without != "dense"), without)

    async def ask(self, stage, body, calls, deadline):
        if self.transport is None:
            raise Invalid("no_authorized_evidence_transport")
        calls.semantic += 1
        while True:
            left = min(30., deadline-time.monotonic())
            if left <= 0:
                raise TimeoutError("turn_deadline")
            attempt = {"stage": stage, "retry_index": 0, "request_sha256": digest(body),
                       "model": body["model"], "usage": None, "status": "started"}
            if calls.attempts and calls.attempts[-1].get("status") == "transient" and calls.attempts[-1]["stage"] == stage:
                attempt["retry_index"] = 1
            calls.attempts.append(attempt)
            started = time.monotonic()
            attempt["started_at"] = datetime.now(timezone.utc).isoformat()
            try:
                envelope = await asyncio.wait_for(self.transport(stage, body, left), left)
                attempt["response_structure"] = evidence.structure(envelope)
                attempt["usage"] = envelope.get("usage") if isinstance(envelope, dict) else None
                attempt["status"] = "received"
                return evidence.parse(envelope, body, independent_conditions=True)
            except TransientTransport:
                attempt["status"] = "transient"
                if calls.retries or time.monotonic() >= deadline:
                    raise Invalid("transport_retry_exhausted") from None
                calls.retries += 1
            except TimeoutError:
                attempt["status"] = "timeout"
                raise
            except Invalid as exc:
                attempt.update(status="rejected", error_code=str(exc), failure_details=exc.details)
                raise
            except Exception:
                attempt["status"] = "transport_error"
                raise Invalid("transport_error") from None
            finally:
                attempt["elapsed_seconds"] = time.monotonic()-started
                attempt["finished_at"] = datetime.now(timezone.utc).isoformat()

    async def repair_conditions(self, request, selected, sources, first, ledger, calls, deadline):
        """Only entered with a fully validated relation and no relation-verification reason."""
        body = evidence.condition_repair_body(request, selected, sources, first)
        trace = {"stage":"verification","purpose":"condition_repair","selected":[t.turn_id for t in selected],
                 "verification_signals":[],"provisional_refs":list(first["direct_refs"]),"budget_excluded":[]}
        if evidence.budget_upper_bound(body) > 120000:
            trace.update(validation_error="context_budget_exceeded", relation_action="preserve_validated_first")
            return ledger, trace
        try:
            result = await self.ask("verification", body, calls, deadline)
        except TimeoutError:
            if time.monotonic() >= deadline:
                raise
            trace.update(validation_error="request_timeout", relation_action="preserve_validated_first")
            return ledger, trace
        except Invalid as exc:
            # No replacement relation was requested. A refusal or conflicting JSON cannot be promoted.
            blocked = str(exc) in ("response_refused","ambiguous_structured_output","multiple_json_values","duplicate_json_key","unexpected_output_item")
            trace.update(validation_error=str(exc), failure_details=exc.details,
                         relation_action="error" if blocked else "preserve_validated_first")
            return ledger, trace
        if set(result)!={"conditions","relation_check"} or result["relation_check"] not in ("consistent","ambiguous","conflict"):
            trace.update(validation_error="invalid_repair_verdict", relation_action="error")
            return ledger, trace
        trace.update(relation_check=result["relation_check"], validation_error=None,
                     relation_action="preserve_validated_first" if result["relation_check"]=="consistent" else "pending")
        try:
            evidence.check_schema(result["conditions"], evidence.array(evidence.CONDITION))
            return add_conditions(ledger, result["conditions"], request), trace
        except Invalid as exc:
            trace["validation_error"] = str(exc)
            return ledger, trace

    async def decide_service(self, request, *, run_id, previous_state, deadline):
        return await self.decide(request, run_id=run_id, previous_state=previous_state, deadline=deadline)

    async def predict(self, request, *, run_id=None, previous_state=None, deadline=None):
        if run_id is None or deadline is None:
            raise Invalid("explicit_state_and_deadline_required")
        return await self.decide(request, run_id=run_id, previous_state=previous_state, deadline=deadline)

    async def decide(self, request, *, run_id, previous_state, deadline):
        deadline = min(deadline, time.monotonic()+120)
        if time.monotonic() >= deadline:
            raise TimeoutError("turn_deadline")
        key = identity(run_id, request, self.engine_id, self.without,
                       self.search.backend.identity if self.search else None)
        binding = (run_id, request.session_id)
        if self.bound is not None and self.bound != binding:
            raise Invalid("foreign_engine_instance")
        self.bound = binding
        index = self.search.snapshot(request.prefix) if self.search else None
        rows, ledger = restore(key, request, previous_state, index)
        graph = {row["turn_id"]: row["parents"] for row in rows}
        prior = [t.turn_id for t in request.prefix]
        explicit, quoted = explicit_and_quoted(request)
        mandatory = [tid for tid in prior if tid in explicit | quoted]
        grasp = self.engine_id == "gasp_v1"
        ledger_on = grasp and self.without != "source_ledger"
        adaptive = grasp and self.without != "adaptive_verification"
        sources = source_candidates(ledger, request) if ledger_on else []
        k = candidate_count(len(prior))
        ranked, retrieval = self.search.rank(request) if self.search else (prior, {})
        recent = prior[-3:][::-1]
        initial = unique(mandatory, recent, [s["source_turn"] for s in sources], ranked[:k])
        extras = expand(ranked, graph, set(initial)) if grasp and self.without != "graph_expansion" else []
        priority = unique(mandatory, recent, [s["source_turn"] for s in sources], extras, ranked[:k]) if self.search else prior
        diagnostics = {"retrieval": retrieval, "candidate_k": k if self.search else None,
                       "explicit_ids": sorted(explicit), "quoted_ids": sorted(quoted), "graph_expansion": extras,
                       "ledger_source_ids": [s["id"] for s in sources], "passes": [],
                       "budget_unit": "serialized_utf8_bytes_plus_256_token_upper_bound"}
        calls = Calls()
        diagnostics.update(base_candidates=ranked[:k] if self.search else None,recent_candidates=recent,
                           source_candidates=sources,initial_candidates=initial)
        parents, direct, witnesses = [], [], {}
        status, code = "error", None
        value, verification = None, None
        proposed_ledger = ledger
        condition_status = "not_extracted"
        condition_error = None
        repair_conditions = False
        for phase in ("evidence", "verification"):
            failure, selected = None, []
            if phase == "verification":
                if verification is None:
                    break
                priority = unique(priority, ranked[:2*k])
                # Broader fallback only when ambiguity/evidence gaps persist and full input fits.
                full = evidence.payload(request, request.prefix, self.without, sources=sources, use_ledger=ledger_on,
                                        verification=verification, repair_conditions=repair_conditions)
                if len(priority) < len(prior) and evidence.budget_upper_bound(full) <= 120000:
                    priority = unique(priority, ranked)
            chosen = list(priority)
            value = None
            entry = {"stage": phase, "before": [i for i in prior if i in chosen],
                     "retrieval_omitted": [i for i in prior if i not in chosen], "budget_excluded": []}
            diagnostics["passes"].append(entry)
            try:
                while True:
                    selected = [t for t in request.prefix if t.turn_id in chosen]
                    body = evidence.payload(request, selected, self.without,
                        sources=[s for s in sources if s["source_turn"] in chosen], use_ledger=ledger_on,
                        verification=verification, repair_conditions=repair_conditions)
                    size = evidence.budget_upper_bound(body)
                    entry.update(selected=[t.turn_id for t in selected], input_token_upper_bound=size)
                    if size <= 120000:
                        break
                    if not self.search or not chosen or chosen[-1] in mandatory:
                        raise Invalid("context_budget_exceeded")
                    entry["budget_excluded"].append(chosen.pop())
                value = await self.ask(phase, body, calls, deadline)
                if "conditions" in value:
                    try:
                        evidence.check_schema(value["conditions"], evidence.array(evidence.CONDITION))
                        proposed_ledger = add_conditions(ledger, value["conditions"], request)
                        condition_status, condition_error, repair_conditions = "verified", None, False
                    except Invalid as exc:
                        proposed_ledger = ledger
                        condition_status, condition_error, repair_conditions = "rejected", str(exc), True
                    fields = body["text"]["format"]["schema"]["properties"]
                    evidence.check_schema({k:v for k,v in value.items() if k!="conditions"},
                                          evidence.obj(**{k:v for k,v in fields.items() if k!="conditions"}))
                evidence.validate(value, request, selected)
            except Invalid as exc:
                failure = str(exc)
                entry["failure_details"] = exc.details
            entry["validation_error"] = failure
            entry["decision"] = (value or {}).get("decision")
            entry["proposed_direct_refs"] = (value or {}).get("direct_refs")
            reasons = signals(value, failure, explicit, sources, request, quoted, phase == "evidence")
            only_conditions = (adaptive and phase=="evidence" and condition_error and not failure and not reasons
                               and value["decision"] in ("dependent","independent"))
            if only_conditions:
                entry["verification_signals"] = ["condition_validation_failed"]
                candidates = [s for s in sources if s["source_turn"] in chosen]
                proposed_ledger, repair = await self.repair_conditions(request, selected, candidates, value, ledger, calls, deadline)
                diagnostics["passes"].append(repair)
                diagnostics["condition_repair"] = repair
                condition_error = repair["validation_error"]
                condition_status = "verified" if condition_error is None else "rejected"
                if repair["relation_action"]=="error":
                    code = condition_error
                    break
                if repair["relation_action"]=="pending":
                    status, code = "pending", "condition_repair_relation_"+repair["relation_check"]
                    break
                # All parents below come from the original validated evidence.
                diagnostics["relation_source"] = "validated_first_after_condition_only_repair"
            elif phase == "evidence" and condition_error and value is not None:
                reasons = unique(reasons, ["condition_validation_failed"])
            entry.setdefault("verification_signals", reasons)
            if adaptive and phase == "evidence" and reasons:
                refs = (value or {}).get("direct_refs")
                verification = {"reasons": reasons, "provisional_refs": [r for r in refs if r in prior] if isinstance(refs,list) else []}
                verification["purpose"] = "redetermine_relation"
                continue
            if failure:
                code = failure
            elif value["decision"] in ("ambiguous", "insufficient") or (phase == "verification" and reasons):
                status, code = "pending", value["missing_context"] or ",".join(reasons) or value["decision"]
            else:
                status = "resolved"
                direct = [tid for tid in prior if tid in value["direct_refs"]]
                parents, witnesses = (evidence.reduce_parents(direct, graph) if self.without != "g03" else (direct, {}))
                parents = parents or ["ROOT"]
            break
        if time.monotonic() >= deadline:
            raise TimeoutError("turn_deadline")
        out_graph = rows+[{"turn_id": request.turn_id, "status": status, "parents": parents}]
        turns = (*request.prefix, request)
        next_state = checkpoint(key, turns, out_graph, self.search.snapshot(turns) if self.search else None, proposed_ledger)
        diagnostics.update(error_code=code, direct_refs=direct, g03_paths=witnesses,
                           decision=(value or {}).get("decision"), evidence=(value or {}).get("evidence", []),
                           alternatives=(value or {}).get("alternatives", []), missing_context=(value or {}).get("missing_context"),
                           condition_status=condition_status, condition_error=condition_error,
                           semantic_call_count=calls.semantic, transport_retry_count=calls.retries,
                           request_count=len(calls.attempts), transport_attempts=calls.attempts)
        if time.monotonic() >= deadline:
            raise TimeoutError("turn_deadline")
        return {"session_id": request.session_id, "turn_id": request.turn_id, "engine_id": self.engine_id,
                "status": status, "parents": parents, "review_required": status == "pending", "diagnostics": diagnostics,
                "usage": {"attempts": [], "provider": "offline_fake_or_unconfigured",
                          "unknown_usage": any(a["usage"] is None for a in calls.attempts),
                          "synthetic_attempts": calls.attempts, "paid_requests": 0},
                "timing": {}, "next_state": next_state}

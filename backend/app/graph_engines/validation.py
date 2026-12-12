"""Report structural violations without repairing raw predictions or running G03."""
from collections.abc import Mapping

from .interface import EngineRequest

REQUIRED = {"session_id", "turn_id", "engine_id", "status", "parents", "review_required", "diagnostics", "usage", "timing"}


def validate_result(result, request: EngineRequest) -> list[str]:
    issues = []
    if not isinstance(result, Mapping):
        return ["result_not_object"]
    if not REQUIRED <= set(result):
        issues.append("missing_fields")
    for key in ("session_id", "turn_id", "engine_id", "status"):
        if type(result.get(key)) is not str:
            issues.append(key + "_not_string")
    if result.get("session_id") != request.session_id:
        issues.append("session_mismatch")
    if result.get("turn_id") != request.turn_id:
        issues.append("turn_mismatch")
    status = result.get("status")
    if status not in ("resolved", "pending", "error"):
        issues.append("invalid_status")
    if type(result.get("review_required")) is not bool:
        issues.append("review_required_not_bool")
    for key in ("diagnostics", "usage", "timing"):
        if not isinstance(result.get(key), Mapping):
            issues.append(key + "_not_object")
    parents = result.get("parents")
    if type(parents) is not list:
        return issues + ["parents_not_array"]
    if any(type(p) is not str for p in parents):
        return issues + ["parent_not_string"]
    if len(set(parents)) != len(parents):
        issues.append("duplicate_parent")
    if "ROOT" in parents and parents != ["ROOT"]:
        issues.append("root_mixed")
    allowed = {t.turn_id for t in request.prefix}
    if any(p != "ROOT" and p not in allowed for p in parents):
        issues.append("parent_not_in_prefix")
    if status == "resolved" and not parents:
        issues.append("resolved_without_parents")
    if status in ("pending", "error") and parents:
        issues.append("nonresolved_with_parents")
    return issues

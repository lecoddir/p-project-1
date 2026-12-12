"""Independent scorer opens gold/strata only after checking sealed predictions."""
from pathlib import Path
import json
import time

from .dataset_loader import approved_manifest, require, sha, safe_member, json_bytes
from .metrics import score_rows, duration_summary, usage_summary


def score_predictions(predictions_path: Path, gold_dir: Path):
    started=time.perf_counter()
    path=Path(predictions_path)
    manifest=json.loads((path.parent/"prediction_manifest.json").read_bytes())
    require(manifest.get("sealed") is True,"predictions must be closed and sealed before gold access")
    raw=path.read_bytes()
    require(sha(raw)==manifest["predictions_sha256"],"prediction manifest hash mismatch")
    require(not raw or raw.endswith(b"\n") and b"\r" not in raw,"prediction LF records")
    identity=manifest["identity"]
    # This guard also prevents scoring the final data during 2-A.
    root=Path(gold_dir).resolve().parent
    fixture=approved_manifest(root)
    require(sha((root/"manifest.json").read_bytes())==identity["fixture_manifest_sha256"],"prediction/dataset identity")
    expected=[(s["session_id"],t) for s in identity["sessions"] for t in s["turn_ids"]]
    order=manifest.get("record_order",expected[:manifest["completed_turns"]])
    lines=raw[:-1].split(b"\n") if raw else []
    require(len(lines)==len(order)==manifest["completed_turns"],"manifest record count")
    predictions=[]
    for line,key in zip(lines,order):
        try:r=json.loads(line)
        except (ValueError,UnicodeError):r=None
        if not isinstance(r,dict):
            r={"session_id":key[0],"turn_id":key[1],"engine_id":identity["engine_id"],"run_id":manifest["run_id"],"_parse_error":True}
        require(isinstance(r,dict) and (r.get("session_id"),r.get("turn_id"))==tuple(key),"prediction record identity/order")
        require(r.get("engine_id")==identity["engine_id"] and r.get("run_id")==manifest["run_id"],"prediction engine/run identity")
        predictions.append(r)
    members={f["path"]:f for f in fixture["files"]}
    def verified_json(name):
        raw=safe_member(root,name).read_bytes();entry=members[name]
        require(sha(raw)==entry["sha256"] and len(raw)==entry["bytes"],"scoring member hash mismatch")
        return json.loads(raw)
    gold={}
    for session in identity["sessions"]:
        sid=session["session_id"]
        doc=verified_json("gold/"+sid+".json")
        require(doc["session_id"]==sid and [g["turn_id"] for g in doc["turns"]]==session["turn_ids"],"gold session/turn identity")
        gold[sid]=doc["turns"]
    summary=score_rows(gold,predictions)
    metadata={r["session_id"]:r for r in verified_json("source_registry.json")["sessions"]}
    groups={}
    for field in ("length_bin","is_synthetic","source_group"):
        groups[field]={}
        for value in sorted({str(metadata[s][field]).lower() if isinstance(metadata[s][field],bool) else str(metadata[s][field]) for s in gold}):
            subset={s:rows for s,rows in gold.items() if (str(metadata[s][field]).lower() if isinstance(metadata[s][field],bool) else str(metadata[s][field]))==value}
            groups[field][value]=score_rows(subset,[p for p in predictions if p["session_id"] in subset])
    timing_path=path.parent/"timings.jsonl"
    timings=[]
    if timing_path.exists():
        traw=timing_path.read_bytes()
        require(sha(traw)==manifest.get("timings_sha256"),"timing journal hash mismatch")
        timings=[json.loads(line) for line in traw.rstrip(b"\n").split(b"\n")] if traw else []
        require(len({(r["session_id"],r["turn_id"]) for r in timings})==len(timings),"duplicate timing record")
        require(all((r["session_id"],r["turn_id"]) in expected and r["run_id"]==manifest["run_id"] for r in timings),"timing identity")
    graph_timing=duration_summary([r.get("graph_seconds") if r.get("started_at") and r.get("finished_at") else None for r in timings],len(expected))
    if "initialization_records" in manifest:
        initialization_timing=duration_summary([r.get("seconds") if r.get("started_at") and r.get("finished_at") else None for r in manifest["initialization_records"]],manifest.get("expected_initializations",len(identity["sessions"])))
        initialization_timing.update(source="initialization_records",coverage="monotonic_elapsed_and_utc_boundaries")
    else:
        # Existing sealed v1 smoke journals predate the boundary timestamp fields.
        # Their measured monotonic durations remain evidence; never synthesize times.
        expected_init=manifest.get("expected_initializations",len(identity["sessions"])*max(1,len(manifest.get("segments",[]))))
        initialization_timing=duration_summary(manifest.get("initialization_seconds",[]),expected_init)
        initialization_timing.update(source="legacy_v1_initialization_seconds",coverage="measured_monotonic_elapsed_only_no_initialization_utc_boundaries",
                                     expected_count_source="planned_count_or_selected_sessions_times_recorded_segments")
    run_wall_timing=duration_summary([s.get("wall_seconds") if s.get("started_at") and s.get("finished_at") else None for s in manifest.get("segments",[])],manifest.get("expected_segments",1))
    return {"label":"synthetic functional validation only; not final performance", "run_id":manifest["run_id"],"engine_id":identity["engine_id"],
        "predictions_sha256":manifest["predictions_sha256"],"overall":summary,"groups":groups,
        "graph_timing":graph_timing,
        "initialization_timing":initialization_timing,
        "run_wall_timing":run_wall_timing,
        "usage":usage_summary(predictions,len(expected),measurement_complete=all(t["status"]=="complete" for t in (graph_timing,initialization_timing,run_wall_timing))),"scoring_seconds":time.perf_counter()-started,"final_dataset_inference":"NOT_RUN"}


def save_report(report, output: Path):
    Path(output).write_bytes(json_bytes(report))

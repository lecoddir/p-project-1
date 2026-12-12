"""Read-only dataset validation. No graph engines or providers are imported."""
from pathlib import Path
from zipfile import ZipFile
import json

from .dataset_loader import FINAL_ZIP_SHA256, FINAL_VERSION, approved_manifest, safe_member, parse_input, require, sha


def validate_dataset(root: Path, *, dataset_kind="synthetic", zip_path=None):
    root = Path(root).resolve()
    manifest_raw = (root / "manifest.json").read_bytes()
    manifest = json.loads(manifest_raw)
    if dataset_kind == "synthetic":
        approved_manifest(root)
    elif dataset_kind == "final":
        require(zip_path is not None, "final integrity validation requires the pinned ZIP")
        archive_raw = Path(zip_path).read_bytes()
        require(sha(archive_raw) == FINAL_ZIP_SHA256, "final archive hash mismatch")
        require(json.loads((root / "source_registry.json").read_bytes())["dataset_version"] == FINAL_VERSION, "final version")
    else:
        raise ValueError("dataset kind")
    entries = manifest["files"]
    require(len(entries) == len({x["path"] for x in entries}), "manifest duplicates")
    expected = {x["path"] for x in entries} | {"manifest.json"}
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    require(actual == expected, "dataset file inventory")
    for item in entries:
        raw = safe_member(root, item["path"]).read_bytes()
        require(len(raw) == item["bytes"] and sha(raw) == item["sha256"], "dataset member mismatch: " + item["path"])
    if dataset_kind == "final":
        require(len(entries) == 328, "final manifest count")
        with ZipFile(zip_path) as z:
            require(z.testzip() is None and len(z.namelist()) == len(expected) and set(z.namelist()) == expected, "final ZIP inventory/CRC")
            for name in expected:
                require(z.read(name) == safe_member(root, name).read_bytes(), "ZIP/disk byte mismatch")
    sessions = turns = scored = edges = 0
    lengths = {"short": 0, "medium": 0, "long": 0}
    for item in entries:
        if not item["path"].startswith("inputs/"):
            continue
        sid = Path(item["path"]).stem
        inp = parse_input(safe_member(root, item["path"]).read_bytes(), sid)
        gold = json.loads((root / "gold" / (sid + ".json")).read_bytes())
        require(set(gold) == {"session_id", "turns"} and gold["session_id"] == sid and len(gold["turns"]) == len(inp.turns), "gold identity")
        previous = set()
        for t, g in zip(inp.turns, gold["turns"]):
            require(set(g) == {"turn_id", "parents", "score"} and g["turn_id"] == t.turn_id and type(g["score"]) is bool, "gold schema")
            p = g["parents"]
            require(p is None and not g["score"] or isinstance(p, list) and p and all(isinstance(x, str) for x in p) and len(p) == len(set(p)) and (p == ["ROOT"] or set(p) <= previous), "gold parents")
            if g["score"]:
                scored += 1
                edges += len(p)
            previous.add(t.turn_id)
        n = len(inp.turns)
        lengths["short" if n <= 10 else "medium" if n <= 30 else "long"] += 1
        sessions += 1
        turns += n
    if dataset_kind == "final":
        require((sessions, turns, scored, edges) == (100, 1972, 1847, 2251) and lengths == {"short":20,"medium":60,"long":20}, "final aggregate")
    return {"status":"passed", "dataset_kind":dataset_kind, "manifest_sha256":sha(manifest_raw), "files":len(entries), "sessions":sessions, "turns":turns, "scored_turns":scored, "gold_edges":edges, "lengths":lengths, "api_calls":0, "inference_performed":False}

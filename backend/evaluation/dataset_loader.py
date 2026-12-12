"""This module never opens gold, reviews, provenance or source strata."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import hashlib
import json

from .fixture_pin import FIXTURE_MANIFEST_SHA256, FIXTURE_VERSION

FINAL_VERSION = "linktomap-eval100-v1.0.0"
DEVELOPMENT_PIN = "0b0e40b69eded00f95605e7b86d4793cf8914c44532a5c1ec794e8e51eafc2f0"
DEVELOPMENT_VERSION = "linktomap-independent-dev-v1"
TEAM_SYNTHETIC_PIN = "78e423078ba063edb8238e62b6824668741bebf5ff7c70747172cd93e86886e5"
CAMPAIGN_PIN = "3d070ee057272455355a81e868293ee4f16c9b45d3d0b0786f195f313b17f1f5"
FINAL_ZIP_SHA256 = "408f1db315be5e1f0368ace20658cfe8c5ad33dd8d573ac52fb208bfa5774e1f"


class DatasetContractError(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise DatasetContractError(message)


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def json_bytes(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def safe_member(root: Path, name: str) -> Path:
    p = PurePosixPath(name)
    require(bool(p.parts) and not p.is_absolute() and ".." not in p.parts and "\\" not in name and ":" not in name, "unsafe manifest path")
    target = root.joinpath(*p.parts).resolve()
    require(target.is_relative_to(root.resolve()), "manifest path leaves dataset")
    return target


@dataclass(frozen=True)
class InputTurn:
    turn_id: str
    question: str
    answer: str


@dataclass(frozen=True)
class InputSession:
    session_id: str
    turns: tuple[InputTurn, ...]
    input_sha256: str


@dataclass(frozen=True)
class InputDataset:
    sessions: tuple[InputSession, ...]
    manifest_sha256: str
    version: str


def approved_manifest(root: Path) -> dict:
    """The same pin is enforced after moving/copying a dataset directory."""
    raw = (root / "manifest.json").read_bytes()
    require(sha(raw) == FIXTURE_MANIFEST_SHA256, "2-A execution accepts only the pinned synthetic_2a fixture; final inference blocked")
    manifest = json.loads(raw)
    require(manifest.get("version") == FIXTURE_VERSION and manifest.get("dataset_kind") == "synthetic", "synthetic fixture identity")
    return manifest


def parse_input(raw: bytes, expected_id: str) -> InputSession:
    doc = json.loads(raw)
    require(isinstance(doc, dict) and set(doc) == {"session_id", "turns"} and doc["session_id"] == expected_id, "input header")
    require(isinstance(doc["turns"], list) and bool(doc["turns"]), "input turns")
    seen, turns = set(), []
    for row in doc["turns"]:
        require(isinstance(row, dict) and set(row) == {"turn_id", "user", "assistant"}, "input-only turn schema")
        require(all(isinstance(row[k], str) and row[k] for k in row), "input text/ID types")
        require(row["turn_id"] not in seen and row["turn_id"] != "ROOT", "duplicate or reserved turn ID")
        seen.add(row["turn_id"])
        turns.append(InputTurn(row["turn_id"], row["user"], row["assistant"]))
    return InputSession(expected_id, tuple(turns), sha(raw))


def load_inputs(input_dir: Path, *, session_ids=None, mode="offline") -> InputDataset:
    require(mode != "official", "official evaluation has no active grant")
    input_dir = Path(input_dir).resolve()
    if mode in ("4a", "4b", "5a", "5b"):
        backend = Path(__file__).resolve().parents[1]
        if mode in ("5a","5b"):
            require(backend.parent.name=="inference", "5AB requires inference-only copy")
            approved = backend.parent/"fixture/inputs"
        else:
            approved = backend/"tests/fixtures/development_3a/inputs"
        require(input_dir==approved, "live source directory rejected")
        if mode=="5a":
            require(session_ids==["PREFLIGHT_5A"],"5A synthetic preflight only")
            raw=Path(__file__).with_name("improvement_smoke.json").read_bytes()
            pin="1f686381342a81a00651f5b409322a0ae676cf2f9b9854ae27f13e36b1854655"
            require(sha(raw)==pin,"5A smoke content changed")
            return InputDataset((parse_input(raw,"PREFLIGHT_5A"),),pin,"independent-5a-smoke")
        if mode=="4a":
            if session_ids==["ADAPTIVE_4A"]:
                blob=Path(__file__).with_name("adaptive_smoke.json").read_bytes()
                pin="8e6805dc1818d0e5483866d2ecfe607356ab4ef6d4b27e79e88020f26c47e80c"
                require(sha(blob)==pin,"adaptive smoke identity")
                return InputDataset((parse_input(blob,"ADAPTIVE_4A"),),pin,"adaptive-4a-smoke")
            blob=Path(__file__).with_name("development_smoke.json").read_bytes()
            pin="171b8329a37ad1265bdbc1cfccdde4bea3a6dba509bbfc3a26d9e8635477875b"
            require(sha(blob)==pin and session_ids==["PREFLIGHT_4A"],"preflight identity")
            return InputDataset((parse_input(blob,"PREFLIGHT_4A"),),pin,"independent-4a-smoke")
        split=(input_dir.parent/"sessions.json").read_bytes()
        require(sha(split)=="300626f7362f79e297fc8977d283201084a4081f6ab53edd2454bd0321229a84","split identity")
        require(session_ids and set(session_ids)<=set(json.loads(split)["tune"]), "tune-only live replay")
        return load_inputs(input_dir,session_ids=session_ids,mode="development")
    require(input_dir.name == "inputs", "input directory must be the fixture inputs directory")
    root = input_dir.parent
    if mode == "campaign-synthetic":
        expected = Path(__file__).resolve().parents[1]/"tests/fixtures/campaign_7a3/inputs"
        require(input_dir == expected.resolve(), "campaign input outside dedicated fixture")
        raw_manifest = (root/"manifest.json").read_bytes()
        require(sha(raw_manifest) == CAMPAIGN_PIN, "7-A3 fixture fingerprint")
        manifest = json.loads(raw_manifest)
    elif mode == "team-synthetic":
        raw_manifest = (root/"manifest.json").read_bytes()
        require(sha(raw_manifest) == TEAM_SYNTHETIC_PIN, "7-A2 accepts only its independent synthetic inputs")
        manifest = json.loads(raw_manifest)
        require(manifest["version"] == "linktomap-team-7a2-new-synthetic-v1", "7-A2 fixture identity")
    elif mode == "development":
        raw_manifest = (root/"manifest.json").read_bytes()
        require(sha(raw_manifest) == DEVELOPMENT_PIN, "unapproved development inputs")
        manifest = json.loads(raw_manifest)
        require(manifest["version"] == DEVELOPMENT_VERSION, "development identity")
    else:
        manifest = approved_manifest(root)
    require(mode in ("offline", "live", "development", "team-synthetic", "campaign-synthetic"), "execution mode")
    allowed = manifest["live_session_ids" if mode == "live" else "offline_session_ids"]
    requested = list(allowed if session_ids is None else session_ids)
    require(requested and len(set(requested)) == len(requested) and set(requested) <= set(allowed), "session selection outside approved mode")
    files = manifest["files"]
    require(len({f["path"] for f in files}) == len(files), "duplicate manifest entry")
    selected = []
    for item in files:  # manifest order, never inferred from numeric IDs
        name = item["path"]
        if PurePosixPath(name).parent != PurePosixPath("inputs"):
            continue
        sid = PurePosixPath(name).stem
        if sid not in requested:
            continue
        raw = safe_member(root, name).read_bytes()
        require(len(raw) == item["bytes"] and sha(raw) == item["sha256"], "input hash mismatch: " + sid)
        selected.append(parse_input(raw, sid))
    require({s.session_id for s in selected} == set(requested), "selected input missing")
    pin = {"team-synthetic":TEAM_SYNTHETIC_PIN,"development":DEVELOPMENT_PIN,"campaign-synthetic":CAMPAIGN_PIN}.get(mode,FIXTURE_MANIFEST_SHA256)
    return InputDataset(tuple(selected), pin, manifest["version"])

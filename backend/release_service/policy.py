"""Validate the release contract before importing the historical service configuration."""
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

BACKEND = Path(__file__).resolve().parents[1]
ROOT = BACKEND.parent
ENGINE = "gasp_v1"
VERSION = "2.1.0"
LABEL = "GASP v2.1 Full"
PIN_FILE_HASH = "841b59897d5ae101d8537a7bc51bb325652970c86f7d90690d89cfc5861c16ee"
CHECKPOINT_CONFIG = "3338bb844fcf013e7fcc7374ce4b071b63ccae542f0212d5ae5dae11a739fce3"
MODEL = "gpt-6-luna"


class PolicyError(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise PolicyError(reason)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def safe_environment(fake):
    fixed = {"GRAPH_ENGINE": ENGINE, "ENGINE_VERSION": VERSION, "GRAPH_ENGINE_VERSION": VERSION, "ANSWER_MODEL": MODEL,
             "OPENAI_REASONING_EFFORT": "none", "OPENAI_MAX_OUTPUT_TOKENS": "1024",
             "ANSWER_HISTORY_CHARS": "12000", "JUDGE_POOLING": "mean", "JUDGE_MAX_TOKENS": "128",
             "JUDGE_EMBED_FILE": "onnx/model_qint8_avx512_vnni.onnx", "JUDGE_LOCAL_ONLY": "true",
             "JUDGE_EMBED_REPO": "intfloat/multilingual-e5-small", "JUDGE_TEXT_PREFIX": "query: ",
             "JUDGE_MODE": "model", "JUDGE_THREADS": "2",
             "LINKTOMAP_MODE": "test" if fake else "service",
             "ANSWER_PROVIDER": "mock" if fake else "openai",
             "LINKTOMAP_SERVICE_TRANSPORT": "fake" if fake else "openai",
             "ANSWER_BASE_URL": "https://api.openai.com/v1"}
    for name, value in fixed.items():
        require(os.environ.get(name, value) == value, "configuration_mismatch:" + name)
    for name in ("WITHOUT", "ABLATION", "GRAPH_ENGINE_WITHOUT", "LINKTOMAP_WITHOUT", "GASP_WITHOUT", "ABLATION_WITHOUT",
                 "JUDGE_WEIGHTS", "ANSWER_EXTRA_BODY", "LINKTOMAP_SMOKE_LEDGER"):
        require(not os.environ.get(name), "configuration_forbidden:" + name)
    require(not (BACKEND / ".env").exists(), "local_dotenv_forbidden")
    require(Path(os.getenv("MODELS_DIR", BACKEND/"models")).resolve() == BACKEND/"models", "foreign_models")
    if fake:
        require(not any(os.environ.get(k) for k in ("OPENAI_API_KEY", "ANSWER_API_KEY",
                    "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")), "credentials_in_fake_process")
        sys.addaudithook(loopback_only)
    os.environ.update(fixed, MODELS_DIR=str(BACKEND/"models"), HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1", PYTHON_DOTENV_DISABLED="1")


def loopback_only(event, args):
    if event == "socket.connect" and isinstance(args[1], tuple):
        try:
            local = ipaddress.ip_address(args[1][0]).is_loopback
        except ValueError:
            local = False
        require(local, "offline_external_connection_blocked")


def pinset():
    path = Path(__file__).with_name("pins.json")
    require(file_hash(path) == PIN_FILE_HASH, "release_pinset_mismatch")
    return json.loads(path.read_bytes())


def verify_bytes():
    pins = pinset()
    aggregate = hashlib.sha256()
    for name, expected in pins["files"].items():
        raw = (BACKEND/name).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == expected, "changed_compute_file:" + name)
        aggregate.update(name.encode() + b"\0" + raw)
    require(aggregate.hexdigest() == pins["compute_sha256"], "aggregate_mismatch")
    for asset in pins["assets"].values():
        require(file_hash(BACKEND/asset["path"]) == asset["sha256"], "asset_mismatch")
    return pins


def verify_profile(pins):
    from app import config, service_graph
    from app.graph_engines.proposed import SWITCHES
    from app.graph_engines.proposed import evidence, state
    from app.graph_engines.proposed.retrieval import digest
    from app.providers.openai_client import MODEL as provider_model
    profile = pins["profile"]
    require(state.ENGINE_VERSION == profile["engine_version"] == VERSION and
            tuple(profile["enabled"]) == SWITCHES[ENGINE] and profile["without"] is None and
            config.GRAPH_ENGINE == profile["engine_id"] == ENGINE and
            config.ANSWER_MODEL == provider_model == MODEL and
            config.OPENAI_REASONING_EFFORT == "none" and config.OPENAI_MAX_OUTPUT_TOKENS == 1024 and
            (service_graph.TURN_SECONDS, service_graph.REQUEST_SECONDS) == (120, 30), "profile_mismatch")
    req = SimpleNamespace(turn_id="T01", question="확인", answer="확인", quote=None)
    checked = {}
    for name, body in {
        "base": evidence.payload(req, [], None, use_ledger=True),
        "verification": evidence.payload(req, [], None, use_ledger=True, verification={}),
        "condition_only": evidence.condition_repair_body(req, [], [], {"decision":"independent","direct_refs":[],"evidence":[]}),
    }.items():
        enforced = body["text"]["format"]
        checked[name] = {"instructions_sha256": hashlib.sha256(body["instructions"].encode()).hexdigest(),
                         "schema_sha256": digest(enforced)}
        require(checked[name] == pins["prompts"][name] and enforced["strict"] and body["model"] == MODEL
                and body["reasoning"] == {"effort":"none"} and body["max_output_tokens"] == 8192,
                "request_template_mismatch:" + name)
    return checked


def checkpoint(value, sid, turn_id=None):
    from app.graph_engines.proposed.retrieval import digest
    if value is None:
        return
    require(isinstance(value, dict) and value.get("engine_id") == ENGINE
            and value.get("schema_version") == "linktomap.proposed-state.v1"
            and value.get("engine_version") == VERSION and value.get("session_id") == str(sid)
            and value.get("run_id") == f"service/{sid}/{ENGINE}"
            and value.get("config_hash") == CHECKPOINT_CONFIG
            and value.get("without") is None and (turn_id is None or value.get("last_turn") == turn_id)
            and value.get("sha256") == digest({k:v for k,v in value.items() if k != "sha256"}),
            "foreign_or_corrupt_checkpoint")

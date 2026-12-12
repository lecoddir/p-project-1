"""서비스 설정. test/evaluation은 실제 .env와 기본 사용자 DATA_DIR를 읽지 않는다."""
import json
import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = BACKEND_DIR.parent
APP_MODE = os.environ.get("LINKTOMAP_MODE", "service").strip().lower()
if APP_MODE not in ("service", "test", "evaluation"):
    raise ValueError("LINKTOMAP_MODE must be service, test, or evaluation")
if APP_MODE in ("test", "evaluation"):
    if not os.environ.get("DATA_DIR", "").strip():
        raise ValueError("test/evaluation requires an explicit isolated DATA_DIR")
else:
    load_dotenv(BACKEND_DIR / ".env")


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _int(name: str, default: int) -> int:
    try:
        return int(_env(name, str(default)))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return default


def _json(name: str) -> dict:
    raw = _env(name)
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


DATA_DIR = Path(_env("DATA_DIR") or BACKEND_DIR / "data" / "openai-service")
if APP_MODE in ("test", "evaluation") and DATA_DIR.resolve().is_relative_to((BACKEND_DIR / "data").resolve()):
    raise ValueError("test/evaluation DATA_DIR must be outside the product data directory")
UPLOAD_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "app.db"
MODELS_DIR = Path(_env("MODELS_DIR") or BACKEND_DIR / "models")
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"
SAMPLE_PATH = BACKEND_DIR / "eval" / "sample_conversations.json"

# ── 답변 생성 모델 ──
ANSWER_PROVIDER = "openai" if APP_MODE == "service" else _env("ANSWER_PROVIDER", "openai").lower()  # anthropic | openai | mock
if ANSWER_PROVIDER not in ("anthropic", "openai", "mock"):
    raise ValueError("unsupported ANSWER_PROVIDER")
ANSWER_MODEL = "gpt-6-luna" if APP_MODE == "service" else _env("ANSWER_MODEL") or ("claude-haiku-5-5" if ANSWER_PROVIDER == "anthropic" else "gpt-6-luna")
ANSWER_HISTORY_CHARS = _int("ANSWER_HISTORY_CHARS", 12000)

# Claude (Anthropic SDK). 인증 정보는 SDK가 ANTHROPIC_API_KEY 등 환경 변수에서 직접 읽는다.
ANSWER_EFFORT = _env("ANSWER_EFFORT", "medium").lower()
if ANSWER_EFFORT not in ("low", "medium", "high", "xhigh", "max"):
    ANSWER_EFFORT = "medium"
ANSWER_MAX_TOKENS = _int("ANSWER_MAX_TOKENS", 64000)
# .env 에 비워 둔 ANTHROPIC_API_KEY= 줄이 다른 인증 방법(ant 프로필 등)을 가리지 않게 한다
for _name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
    if os.environ.get(_name) == "":
        del os.environ[_name]
HAS_ANTHROPIC_CREDENTIALS = any(
    os.environ.get(n) for n in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE")
)

# 공식 OpenAI Responses 전용. 임의 호환 endpoint/extra_body는 클라이언트가 거부한다.
ANSWER_BASE_URL = _env("ANSWER_BASE_URL", "https://api.openai.com/v1")
ANSWER_API_KEY = _env("ANSWER_API_KEY")
OPENAI_API_KEY = _env("OPENAI_API_KEY")
ANSWER_EXTRA_BODY = _json("ANSWER_EXTRA_BODY")
OPENAI_REASONING_EFFORT = "none"
OPENAI_MAX_OUTPUT_TOKENS = min(_int("OPENAI_MAX_OUTPUT_TOKENS", 1024), 1024)
ANSWER_IS_LOCAL = False

# mock은 명시적으로 선택한다. 키 누락을 정상 가짜 답변으로 숨기지 않는다.
ANSWER_MOCK = ANSWER_PROVIDER == "mock" or ANSWER_MODEL.lower() == "mock"
SERVICE_RELATION_TRANSPORT = ("openai" if APP_MODE == "service" else
                              _env("LINKTOMAP_SERVICE_TRANSPORT", "fake" if ANSWER_MOCK else "disabled"))
if SERVICE_RELATION_TRANSPORT not in ("fake","disabled","openai"):
    raise ValueError("invalid service graph transport")

# ── 노드 판단 모델 (로컬 CPU, ONNX) ──
JUDGE_MODE = _env("JUDGE_MODE", "model").lower()  # model | baseline
JUDGE_LOCAL_ONLY = _env("JUDGE_LOCAL_ONLY", "true").lower() not in ("0", "false", "no")
GRAPH_ENGINE = _env("GRAPH_ENGINE", "baseline_openai_replay")
JUDGE_EMBED_REPO = _env("JUDGE_EMBED_REPO", "intfloat/multilingual-e5-small")
# 8비트 양자화 모델(113MB): 원본(448MB)과 임베딩 코사인 0.996, CPU에서 2~4배 빠르다
JUDGE_EMBED_FILE = _env("JUDGE_EMBED_FILE", "onnx/model_qint8_avx512_vnni.onnx")
_prefix = os.environ.get("JUDGE_TEXT_PREFIX", "query: ")
JUDGE_TEXT_PREFIX = _prefix if not _prefix or _prefix.endswith(" ") else _prefix + " "
JUDGE_POOLING = _env("JUDGE_POOLING", "mean").lower()  # mean | cls
JUDGE_MAX_TOKENS = _int("JUDGE_MAX_TOKENS", 128)
# 노트북 CPU(성능·효율 코어 혼합)에서는 스레드를 적게 쓰는 쪽이 오히려 빠르고 안정적이었다
JUDGE_THREADS = _int("JUDGE_THREADS", 2)
JUDGE_ACCEPT = _float("JUDGE_ACCEPT", 0.55)
JUDGE_WEIGHTS = Path(_env("JUDGE_WEIGHTS") or BACKEND_DIR / "app" / "judge_weights.json")

# ── 자료 파일 ──
MAX_UPLOAD_MB = _int("MAX_UPLOAD_MB", 20)
ALLOWED_UPLOADS = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}

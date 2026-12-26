"""Centralized environment-driven configuration for the IndicQA Knowledge Platform."""

import os
import secrets
from pathlib import Path
from typing import List, Optional

BASE_DIR = Path(__file__).resolve().parent.parent


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_optional_float(name: str) -> Optional[float]:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    try:
        return float(raw.strip())
    except ValueError:
        return None


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, int(raw.strip()))
    except ValueError:
        return default


# Paths
READER_DIR = Path(os.environ.get("READER_MODEL_DIR", str(BASE_DIR / "reader_large_ft")))
DATA_DIR = Path(os.environ.get("INDICQA_DATA_DIR", str(BASE_DIR / "data")))
UPLOAD_DIR = Path(os.environ.get("UPLOAD_DIR", str(BASE_DIR / "uploads")))
INDEX_DIR = Path(os.environ.get("INDEX_DIR", str(BASE_DIR / "uploads" / "indexes")))
LOG_DIR = Path(os.environ.get("LOG_DIR", str(BASE_DIR / "uploads" / "logs")))

# Ensure private storage directories exist
for _d in (UPLOAD_DIR, INDEX_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Database (MySQL 8.0 default via PyMySQL; SQLite supported via DATABASE_URL for local/tests)
DATABASE_URL = os.environ.get(
    "DATABASE_URL",
    "mysql+pymysql://root:password@localhost:3306/indicqa_platform?charset=utf8mb4",
)
DB_AUTO_CREATE_TABLES = _env_bool("DB_AUTO_CREATE_TABLES", False)

# Auth / JWT
JWT_SECRET_KEY = os.environ.get("JWT_SECRET_KEY") or secrets.token_urlsafe(48)
JWT_ALGORITHM = os.environ.get("JWT_ALGORITHM", "HS256")
ACCESS_TOKEN_EXPIRE_MINUTES = _env_int("ACCESS_TOKEN_EXPIRE_MINUTES", 60)
REFRESH_TOKEN_EXPIRE_DAYS = _env_int("REFRESH_TOKEN_EXPIRE_DAYS", 7)

# Uploads & security
MAX_UPLOAD_MB = _env_int("MAX_UPLOAD_MB", 25)
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
ALLOWED_UPLOAD_EXTENSIONS = {".pdf", ".docx", ".txt"}
CHUNK_TARGET_CHARS = _env_int("CHUNK_TARGET_CHARS", 900, minimum=150)
CHUNK_OVERLAP_CHARS = _env_int("CHUNK_OVERLAP_CHARS", 150, minimum=0)

# RAG / CPU Performance (preserving existing IndicQA optimizations)
RETRIEVAL_TOP_N = _env_int("RETRIEVAL_TOP_N", 30)
BGE_QUANTIZE_INT8 = _env_bool("BGE_QUANTIZE_INT8", True)
BGE_BATCH_SIZE = _env_int("BGE_BATCH_SIZE", 4)
BGE_TOP_K = _env_int("BGE_TOP_K", 15)
BGE_MAX_LENGTH = _env_int("BGE_MAX_LENGTH", 512, minimum=64)
TORCH_NUM_THREADS = _env_int("TORCH_NUM_THREADS", 4)
TORCH_NUM_INTEROP_THREADS = _env_int("TORCH_NUM_INTEROP_THREADS", 1)
INFERENCE_MAX_CONCURRENCY = _env_int("INFERENCE_MAX_CONCURRENCY", 1)
EMBED_BATCH_SIZE = _env_int("EMBED_BATCH_SIZE", 8)
SKIP_MODEL_LOAD = _env_bool("SKIP_MODEL_LOAD", False)

# Answerability / abstention thresholds
NO_ANSWER_BGE_THRESHOLD = _env_optional_float("NO_ANSWER_BGE_THRESHOLD")
NO_ANSWER_READER_THRESHOLD = _env_optional_float("NO_ANSWER_READER_THRESHOLD")
NO_ANSWER_READER_LOGIT_THRESHOLD = _env_optional_float("NO_ANSWER_READER_LOGIT_THRESHOLD")
_null_diff_env = _env_optional_float("NO_ANSWER_NULL_DIFF_THRESHOLD")
NO_ANSWER_NULL_DIFF_THRESHOLD = 0.0 if _null_diff_env is None else _null_diff_env

# Optional local Ollama LLM answerer (100% offline/free; disabled by default)
USE_OLLAMA_LLM = _env_bool("USE_OLLAMA_LLM", False)
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_TIMEOUT_SECONDS = _env_int("OLLAMA_TIMEOUT_SECONDS", 60, minimum=5)

# Built-in read-only IndicQA KB identifier
BUILTIN_INDICQA_SLUG = "indicqa-builtin"

# CORS
def get_cors_origins() -> List[str]:
    raw = os.environ.get("APP_CORS_ORIGINS", "")
    if raw.strip():
        return [o.strip() for o in raw.split(",") if o.strip()]
    return [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ]

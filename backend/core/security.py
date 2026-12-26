"""Security utilities: password hashing, JWT tokens, and safe file handling."""

import base64
import hashlib
import hmac
import json
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from core import config

_PBKDF2_ITERATIONS = 260_000


def hash_password(password: str) -> str:
    """Hash a password using PBKDF2-HMAC-SHA256 with a per-user random salt."""
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${base64.b64encode(salt).decode()}${base64.b64encode(dk).decode()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Constant-time verification of a password against its stored hash."""
    try:
        algo, iter_str, salt_b64, dk_b64 = stored_hash.split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        salt = base64.b64decode(salt_b64.encode())
        expected = base64.b64decode(dk_b64.encode())
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(text: str) -> bytes:
    pad = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + pad)


def _create_jwt(payload: Dict[str, Any]) -> str:
    """Create an HS256 JWT (uses PyJWT if installed, otherwise stdlib HMAC-SHA256)."""
    try:
        import jwt  # type: ignore

        return jwt.encode(payload, config.JWT_SECRET_KEY, algorithm=config.JWT_ALGORITHM)
    except ImportError:
        header = {"alg": "HS256", "typ": "JWT"}
        h_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
        p_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        signing_input = f"{h_b64}.{p_b64}".encode("ascii")
        sig = hmac.new(config.JWT_SECRET_KEY.encode("utf-8"), signing_input, hashlib.sha256).digest()
        return f"{h_b64}.{p_b64}.{_b64url_encode(sig)}"


def decode_jwt(token: str) -> Dict[str, Any]:
    """Verify and decode an HS256 JWT. Raises ValueError on invalid/expired tokens."""
    try:
        import jwt  # type: ignore

        return jwt.decode(token, config.JWT_SECRET_KEY, algorithms=[config.JWT_ALGORITHM])
    except ImportError:
        parts = token.split(".")
        if len(parts) != 3:
            raise ValueError("Invalid token format")
        h_b64, p_b64, s_b64 = parts
        signing_input = f"{h_b64}.{p_b64}".encode("ascii")
        expected_sig = hmac.new(config.JWT_SECRET_KEY.encode("utf-8"), signing_input, hashlib.sha256).digest()
        actual_sig = _b64url_decode(s_b64)
        if not hmac.compare_digest(actual_sig, expected_sig):
            raise ValueError("Invalid token signature")
        payload = json.loads(_b64url_decode(p_b64).decode("utf-8"))
        exp = payload.get("exp")
        if exp is not None and datetime.now(timezone.utc).timestamp() > float(exp):
            raise ValueError("Token has expired")
        return payload
    except Exception as exc:
        raise ValueError(str(exc)) from exc


def create_access_token(user_id: int, email: str, role: str) -> str:
    now = datetime.now(timezone.utc)
    exp = now + timedelta(minutes=config.ACCESS_TOKEN_EXPIRE_MINUTES)
    payload = {
        "sub": str(user_id),
        "email": email,
        "role": role,
        "type": "access",
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    return _create_jwt(payload)


def create_refresh_token(user_id: int) -> tuple[str, str, datetime]:
    """Return (raw_token, sha256_hash, expires_at_utc)."""
    now = datetime.now(timezone.utc)
    exp = now + timedelta(days=config.REFRESH_TOKEN_EXPIRE_DAYS)
    raw = f"{uuid.uuid4().hex}.{secrets.token_urlsafe(32)}"
    token_hash = hash_token(raw)
    return raw, token_hash, exp


def hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def safe_storage_name(original_filename: str) -> tuple[str, str]:
    """Return (safe_display_name, generated_storage_filename)."""
    cleaned = Path(original_filename).name.replace("\x00", "").strip()
    ext = Path(cleaned).suffix.lower()
    generated = f"{uuid.uuid4().hex}{ext}"
    return cleaned or f"document{ext}", generated


def resolve_safe_path(base_dir: Path, relative_path: str) -> Path:
    """Resolve a path inside base_dir, preventing path traversal attacks."""
    base_resolved = base_dir.resolve()
    candidate = (base_resolved / relative_path).resolve()
    try:
        candidate.relative_to(base_resolved)
    except ValueError as exc:
        raise ValueError("Invalid storage path (traversal blocked)") from exc
    return candidate


def validate_file_magic(ext: str, content_head: bytes) -> bool:
    """Lightweight content check ensuring extension matches file header."""
    if ext == ".pdf":
        return content_head.startswith(b"%PDF")
    if ext == ".docx":
        # DOCX is a ZIP archive starting with PK\x03\x04
        return content_head.startswith(b"PK\x03\x04") or content_head.startswith(b"PK\x05\x06")
    if ext == ".txt":
        # Reject obvious binary executables/NUL bytes
        return b"\x00" not in content_head[:1024]
    return False

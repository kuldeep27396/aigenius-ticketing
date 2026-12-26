"""Password hashing and session tokens."""

import hashlib
import hmac
import os
from datetime import datetime, timedelta, timezone
from typing import Optional
from uuid import UUID

import jwt

from src.config import settings

ALGORITHM = "HS256"


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return f"{salt.hex()}:{digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        salt_hex, digest_hex = stored.split(":", 1)
    except ValueError:
        return False
    salt = bytes.fromhex(salt_hex)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return hmac.compare_digest(digest.hex(), digest_hex)


def create_token(user_id: UUID, organization_id: UUID, role: str, email: str) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": str(user_id),
        "org": str(organization_id),
        "role": role,
        "email": email,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=settings.jwt_expire_minutes)).timestamp()),
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=ALGORITHM)


def decode_token(token: str) -> Optional[dict]:
    try:
        return jwt.decode(token, settings.jwt_secret, algorithms=[ALGORITHM])
    except jwt.PyJWTError:
        return None


DUMMY_PASSWORD_HASH = hash_password("not-a-real-password")
SESSION_COOKIE = "aigenius_session"


def session_cookie_params() -> dict:
    secure = settings.environment in {"production", "staging"} or bool(os.getenv("VERCEL"))
    return {
        "key": SESSION_COOKIE,
        "httponly": True,
        "samesite": "lax",
        "secure": secure,
        "path": "/",
        "max_age": settings.jwt_expire_minutes * 60,
    }


def token_from_request(request) -> Optional[str]:
    header = request.headers.get("Authorization") or ""
    if header.lower().startswith("bearer "):
        token = header.split(" ", 1)[1].strip()
        if token:
            return token
    cookie = request.cookies.get(SESSION_COOKIE)
    return cookie or None


def verify_password_or_dummy(password: str, stored: Optional[str]) -> bool:
    """Always perform a hash comparison so missing accounts take similar time."""
    if stored:
        return verify_password(password, stored)
    verify_password(password, DUMMY_PASSWORD_HASH)
    return False

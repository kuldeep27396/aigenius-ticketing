"""Request security: rate limits, API keys, and ingest tokens."""

from __future__ import annotations

import hmac
import time
from collections import defaultdict
from threading import Lock

from fastapi import Depends, Header, HTTPException, Request

from src.config import settings
from src.desk.auth import decode_token

_lock = Lock()
_hits: dict[str, list[float]] = defaultdict(list)


def client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def reset_rate_limits() -> None:
    with _lock:
        _hits.clear()


def hit_rate_limit(key: str, limit: int, window_seconds: int = 60) -> bool:
    """Return True if the caller is over the limit."""
    now = time.monotonic()
    with _lock:
        stamps = [stamp for stamp in _hits[key] if now - stamp < window_seconds]
        stamps.append(now)
        _hits[key] = stamps
        return len(stamps) > limit


def enforce_login_rate_limit(request: Request, email: str) -> None:
    ip = client_ip(request)
    key = f"login:{ip}:{email.lower()}"
    if hit_rate_limit(key, settings.login_max_attempts, 60):
        raise HTTPException(status_code=429, detail="Too many sign-in attempts. Try again in a minute.")


def _header_matches(received: str | None, expected: str | None) -> bool:
    if not received or not expected:
        return False
    left = received.encode("utf-8")
    right = expected.encode("utf-8")
    if len(left) != len(right):
        hmac.compare_digest(right, right)
        return False
    return hmac.compare_digest(left, right)


def require_ingest_token(x_ingest_token: str | None = Header(default=None, alias="X-Ingest-Token")) -> None:
    token = settings.email_ingest_token
    if not token:
        raise HTTPException(status_code=503, detail="Email intake is not configured")
    if not _header_matches(x_ingest_token, token):
        raise HTTPException(status_code=401, detail="Invalid ingest token")


def require_cron_secret(request: Request) -> None:
    secret = settings.cron_secret
    if not secret:
        raise HTTPException(status_code=503, detail="Cron endpoint is not configured")
    header_token = request.headers.get("x-cron-secret")
    authorization = request.headers.get("authorization") or ""
    bearer = authorization[7:].strip() if authorization.lower().startswith("bearer ") else None
    if _header_matches(header_token, secret) or _header_matches(bearer, secret):
        return
    raise HTTPException(status_code=401, detail="Invalid cron secret")


async def require_service_auth(
    request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> None:
    """Protect legacy SLA and triage APIs in production, or whenever API_KEY is set."""
    if settings.environment == "development" and not settings.api_key:
        return
    if settings.api_key and _header_matches(x_api_key, settings.api_key):
        return
    header = request.headers.get("Authorization", "")
    if header.startswith("Bearer ") and decode_token(header.removeprefix("Bearer ").strip()):
        return
    raise HTTPException(status_code=401, detail="API key or signed-in session required")

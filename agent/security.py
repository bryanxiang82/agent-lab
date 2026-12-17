"""API authentication, per-user session scoping, and rate limiting."""

from __future__ import annotations

import hmac
import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request

LOOPBACK = {"127.0.0.1", "::1", "localhost"}
LOCAL_PRINCIPAL = "local"


class Authenticator:
    """Resolve the caller ("principal") from an API key.

    Keys are sent as "Authorization: Bearer <key>" or "X-API-Key: <key>".
    With no keys configured, only requests from this machine are allowed,
    as the "local" principal, so an accidentally exposed server stays closed.
    """

    def __init__(self, principals: dict[str, str]):
        self.principals = principals

    def __call__(self, request: Request) -> str:
        key = request.headers.get("x-api-key", "")
        auth = request.headers.get("authorization", "")
        if not key and auth.lower().startswith("bearer "):
            key = auth[7:].strip()

        if not self.principals:
            host = request.client.host if request.client else ""
            if host in LOOPBACK:
                return LOCAL_PRINCIPAL
            raise HTTPException(
                403, "No API keys are configured, so only local requests are allowed."
            )

        for known, name in self.principals.items():
            if key and hmac.compare_digest(key, known):
                return name
        raise HTTPException(401, "Missing or invalid API key.", headers={"WWW-Authenticate": "Bearer"})


def scoped(principal: str, session_id: str) -> str:
    """Internal session id: each principal only sees its own sessions."""
    return f"{principal}/{session_id}"


def unscoped(principal: str, internal_id: str) -> str | None:
    prefix = f"{principal}/"
    return internal_id[len(prefix):] if internal_id.startswith(prefix) else None


class RateLimiter:
    """Sliding-window limit: at most `limit` calls per `window` seconds per key."""

    def __init__(self, limit: int, window: float = 60.0):
        self.limit = limit
        self.window = window
        self._calls: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        if self.limit <= 0:
            return
        now = time.monotonic()
        with self._lock:
            calls = self._calls[key]
            while calls and now - calls[0] >= self.window:
                calls.popleft()
            if len(calls) >= self.limit:
                retry = int(self.window - (now - calls[0])) + 1
                raise HTTPException(
                    429,
                    f"Rate limit of {self.limit} requests per minute exceeded.",
                    headers={"Retry-After": str(retry)},
                )
            calls.append(now)

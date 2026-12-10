"""Authentication utilities: YAML user store, bcrypt, rate limiting, and JWT validation."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Deque, Dict, Tuple

import bcrypt
import jwt
import yaml
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import get_settings
from app.rbac import RBACPolicyError, get_allowed_departments

# Constant-time dummy bcrypt hash (cost 12) to prevent username-enumeration timing attacks.
_DUMMY_BCRYPT_HASH = "$2b$12$VMjmwfzbb7U7alTHft2UUeCwlrBOEQ8quaK5Duxot5qPTffx99ypC"
_bearer_scheme = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class UserRecord:
    """Stored user identity with bcrypt-hashed password and assigned RBAC role."""

    username: str
    password_hash: str
    role: str
    demo: bool = False


class LoginRateLimiter:
    """Sliding-window failed-login limiter with temporary lockout and concurrency reservation."""

    def __init__(self) -> None:
        self._failures: Dict[Tuple[str, str], Deque[float]] = defaultdict(deque)
        self._ip_failures: Dict[str, Deque[float]] = defaultdict(deque)
        self._in_flight: Dict[Tuple[str, str], int] = defaultdict(int)
        self._ip_in_flight: Dict[str, int] = defaultdict(int)
        self._lockouts: Dict[Tuple[str, str], float] = {}
        self._lock = threading.Lock()

    def _prune(self, dq: Deque[float], now: float, window: int) -> None:
        cutoff = now - window
        while dq and dq[0] < cutoff:
            dq.popleft()

    def begin_attempt(self, client_ip: str, username: str) -> None:
        """Atomically check lockout/limits and reserve an in-flight attempt slot."""
        settings = get_settings()
        now = time.monotonic()
        key = (client_ip, username.strip().lower())
        with self._lock:
            until = self._lockouts.get(key)
            if until and until > now:
                retry_after = max(1, int(until - now))
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Too many failed login attempts. Try again later.",
                    headers={"Retry-After": str(retry_after)},
                )
            if until and until <= now:
                self._lockouts.pop(key, None)

            dq = self._failures[key]
            self._prune(dq, now, settings.login_window_seconds)
            in_flight_user = self._in_flight[key]
            if len(dq) + in_flight_user >= settings.login_max_attempts:
                if not until or until <= now:
                    self._lockouts[key] = now + settings.login_lockout_seconds
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Too many failed login attempts. Try again later.",
                    headers={"Retry-After": str(settings.login_lockout_seconds)},
                )

            ip_dq = self._ip_failures[client_ip]
            self._prune(ip_dq, now, settings.login_window_seconds)
            if len(ip_dq) + self._ip_in_flight[client_ip] >= settings.login_max_attempts * 3:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Too many failed login attempts. Try again later.",
                    headers={"Retry-After": str(settings.login_lockout_seconds)},
                )

            self._in_flight[key] = in_flight_user + 1
            self._ip_in_flight[client_ip] += 1

    def check_allowed(self, client_ip: str, username: str) -> None:
        settings = get_settings()
        now = time.monotonic()
        key = (client_ip, username.strip().lower())
        with self._lock:
            until = self._lockouts.get(key)
            if until and until > now:
                retry_after = max(1, int(until - now))
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Too many failed login attempts. Try again later.",
                    headers={"Retry-After": str(retry_after)},
                )
            if until and until <= now:
                self._lockouts.pop(key, None)

            ip_dq = self._ip_failures[client_ip]
            self._prune(ip_dq, now, settings.login_window_seconds)
            if len(ip_dq) >= settings.login_max_attempts * 3:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Too many failed login attempts. Try again later.",
                    headers={"Retry-After": str(settings.login_lockout_seconds)},
                )

    def finish_attempt(self, client_ip: str, username: str, *, success: bool) -> None:
        """Release the in-flight reservation and record success or failure atomically."""
        settings = get_settings()
        now = time.monotonic()
        key = (client_ip, username.strip().lower())
        with self._lock:
            if self._in_flight.get(key, 0) > 1:
                self._in_flight[key] -= 1
            else:
                self._in_flight.pop(key, None)
            if self._ip_in_flight.get(client_ip, 0) > 1:
                self._ip_in_flight[client_ip] -= 1
            else:
                self._ip_in_flight.pop(client_ip, None)

            if success:
                self._failures.pop(key, None)
                self._lockouts.pop(key, None)
                return

            dq = self._failures[key]
            self._prune(dq, now, settings.login_window_seconds)
            dq.append(now)

            ip_dq = self._ip_failures[client_ip]
            self._prune(ip_dq, now, settings.login_window_seconds)
            ip_dq.append(now)

            if len(dq) >= settings.login_max_attempts:
                self._lockouts[key] = now + settings.login_lockout_seconds
                dq.clear()

    def record_failure(self, client_ip: str, username: str) -> None:
        settings = get_settings()
        now = time.monotonic()
        key = (client_ip, username.strip().lower())
        with self._lock:
            dq = self._failures[key]
            self._prune(dq, now, settings.login_window_seconds)
            dq.append(now)

            ip_dq = self._ip_failures[client_ip]
            self._prune(ip_dq, now, settings.login_window_seconds)
            ip_dq.append(now)

            if len(dq) >= settings.login_max_attempts:
                self._lockouts[key] = now + settings.login_lockout_seconds
                dq.clear()

    def record_success(self, client_ip: str, username: str) -> None:
        key = (client_ip, username.strip().lower())
        with self._lock:
            self._failures.pop(key, None)
            self._lockouts.pop(key, None)

    def reset(self) -> None:
        with self._lock:
            self._failures.clear()
            self._ip_failures.clear()
            self._in_flight.clear()
            self._ip_in_flight.clear()
            self._lockouts.clear()


_rate_limiter = LoginRateLimiter()


def get_rate_limiter() -> LoginRateLimiter:
    """Return singleton LoginRateLimiter instance."""
    return _rate_limiter


@lru_cache(maxsize=1)
def load_users(config_path: str | None = None, demo_mode: bool | None = None) -> Dict[str, UserRecord]:
    """Load user accounts from config/users.yaml, gating demo accounts behind DEMO_MODE."""
    settings = get_settings()
    path = Path(config_path) if config_path else settings.resolve_path(settings.users_config_path)
    allow_demo = settings.demo_mode if demo_mode is None else demo_mode
    if not path.exists():
        return {}

    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    entries = raw.get("users") or []
    users: Dict[str, UserRecord] = {}
    for item in entries:
        is_demo = bool(item.get("demo", False))
        if is_demo and not allow_demo:
            continue
        uname = str(item["username"]).strip()
        users[uname.lower()] = UserRecord(
            username=uname,
            password_hash=str(item["password_hash"]),
            role=str(item["role"]).strip(),
            demo=is_demo,
        )
    return users


def reload_users() -> None:
    """Clear cached user store (used when settings/DEMO_MODE change in tests)."""
    load_users.cache_clear()


def hash_password(plain_password: str) -> str:
    """Hash a plaintext password using bcrypt."""
    return bcrypt.hashpw(plain_password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against its bcrypt hash."""
    try:
        return bcrypt.checkpw(plain_password.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:
        return False


def authenticate_user(username: str, password: str, *, client_ip: str = "local") -> UserRecord:
    """
    Authenticate user with constant-time bcrypt verification and atomic rate-limit protection.
    """
    limiter = get_rate_limiter()
    limiter.begin_attempt(client_ip, username)

    success = False
    try:
        users = load_users()
        record = users.get(username.strip().lower())
        target_hash = record.password_hash if record else _DUMMY_BCRYPT_HASH
        password_ok = verify_password(password, target_hash)
        success = bool(record and password_ok)
    finally:
        limiter.finish_attempt(client_ip, username, success=success)

    if not success or not record:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return record


def create_access_token(*, username: str, role: str) -> str:
    """Issue a signed HS256 JWT containing username and verified role."""
    settings = get_settings()
    now = datetime.now(timezone.utc)
    payload = {
        "sub": username,
        "role": role,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=settings.jwt_expire_minutes)).timestamp()),
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def decode_access_token(token: str) -> Dict[str, str]:
    """
    Decode and validate a JWT token, explicitly rejecting alg=none, expired,
    tampered, or unknown-role tokens.
    """
    settings = get_settings()
    try:
        header = jwt.get_unverified_header(token)
        alg = str(header.get("alg", "")).strip()
        if alg.lower() == "none" or alg != settings.jwt_algorithm:
            raise jwt.InvalidAlgorithmError("Disallowed JWT algorithm")

        payload = jwt.decode(
            token,
            settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
            options={
                "require": ["sub", "role", "exp", "iat"],
                "verify_signature": True,
                "verify_exp": True,
            },
        )
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication token has expired",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    except jwt.InvalidTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    username = str(payload.get("sub", "")).strip()
    role = str(payload.get("role", "")).strip()
    if not username or not role:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token missing required claims",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        get_allowed_departments(role)
    except RBACPolicyError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Role in token is not permitted",
        ) from exc

    return {"username": username, "role": role}


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> Dict[str, str]:
    """FastAPI dependency returning authenticated user identity and role from JWT."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return decode_access_token(credentials.credentials)

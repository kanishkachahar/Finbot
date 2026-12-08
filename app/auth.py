"""Authentication utilities: bcrypt password verification and JWT issuance/validation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict

import bcrypt
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import get_settings
from app.rbac import RBACPolicyError, get_allowed_departments


@dataclass(frozen=True)
class UserRecord:
    """Stored user identity with bcrypt-hashed password and assigned RBAC role."""

    username: str
    password_hash: str
    role: str


# Seeded demo users covering every RBAC role (bcrypt cost 12; zero plaintext passwords).
_USERS_DB: Dict[str, UserRecord] = {
    "tony": UserRecord(
        username="Tony",
        password_hash="$2b$12$VMjmwfzbb7U7alTHft2UUeCwlrBOEQ8quaK5Duxot5qPTffx99ypC",
        role="engineering",
    ),
    "peter": UserRecord(
        username="Peter",
        password_hash="$2b$12$5SCbkaw7WTZHFxevfH205.PMDJLEo19e8qXjRNfvsf921R0ZQFrES",
        role="engineering",
    ),
    "sam": UserRecord(
        username="Sam",
        password_hash="$2b$12$yqZikjESdheXLA9H.weXEuvNW2gyZ8B2mO2LUp/lL7rzuWf9xenma",
        role="finance",
    ),
    "natasha": UserRecord(
        username="Natasha",
        password_hash="$2b$12$Z.0yLHalifZteImPuAx8OOsZDTqUn.qv2qTni3cDOJpkibmi5vwLa",
        role="hr",
    ),
    "bruce": UserRecord(
        username="Bruce",
        password_hash="$2b$12$17q0Z75CNW0dCzDLWj4e5udRwmiY2sb1392Ob7C3FG5NciUo2fSOG",
        role="marketing",
    ),
    "sid": UserRecord(
        username="Sid",
        password_hash="$2b$12$dL9MZX17006FqvT3n3NJhOsGn6qUMtzFj7IwSXANUGaN8mYiv1Wfq",
        role="marketing",
    ),
    "alex": UserRecord(
        username="Alex",
        password_hash="$2b$12$KhUFdvxsfPti9Hv3RhkhCOgU0PrAju6UzxjslUW/uwG/7GqchfIMm",
        role="general",
    ),
    "admin": UserRecord(
        username="Admin",
        password_hash="$2b$12$6pE9CkPlgFjPZBcfqJt9juF4z.ZNtfqP6Iu12o1tDCyghwW7HN/d2",
        role="c_level",
    ),
}

_bearer_scheme = HTTPBearer(auto_error=False)


def hash_password(plain_password: str) -> str:
    """Hash a plaintext password using bcrypt."""
    return bcrypt.hashpw(plain_password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against its bcrypt hash."""
    try:
        return bcrypt.checkpw(plain_password.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:
        return False


def authenticate_user(username: str, password: str) -> UserRecord:
    """Look up user (case-insensitive username) and verify bcrypt password."""
    record = _USERS_DB.get(username.strip().lower())
    if not record or not verify_password(password, record.password_hash):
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
    return jwt.encode(payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)


def decode_access_token(token: str) -> Dict[str, str]:
    """Decode and validate a JWT token, rejecting expired, tampered, or invalid roles."""
    settings = get_settings()
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret_key,
            algorithms=[settings.jwt_algorithm],
            options={"require": ["sub", "role", "exp"]},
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

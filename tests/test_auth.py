"""Unit tests for bcrypt password hashing, JWT integrity, and RBAC claim checks."""

from datetime import datetime, timedelta, timezone

import jwt
import pytest
from fastapi import HTTPException

from app.auth import (
    authenticate_user,
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from app.config import get_settings


def test_bcrypt_hash_and_verify() -> None:
    pw = "SuperSecret123!"
    hashed = hash_password(pw)
    assert hashed != pw
    assert hashed.startswith("$2b$")
    assert verify_password(pw, hashed) is True
    assert verify_password("wrong-password", hashed) is False


def test_authenticate_seeded_users_all_roles() -> None:
    expected = [
        ("Tony", "password123", "engineering"),
        ("Sam", "financepass", "finance"),
        ("Natasha", "hrpass123", "hr"),
        ("Bruce", "securepass", "marketing"),
        ("Alex", "generalpass", "general"),
        ("Admin", "adminpass123", "c_level"),
        ("Kanishka Chahar", "kanishka123", "c_level"),
        ("Siddharth Soni", "siddharth123", "finance"),
    ]
    for username, password, expected_role in expected:
        rec = authenticate_user(username, password)
        assert rec.role == expected_role


def test_authenticate_rejects_bad_password() -> None:
    with pytest.raises(HTTPException) as exc:
        authenticate_user("Tony", "wrongpass")
    assert exc.value.status_code == 401


def test_jwt_roundtrip_and_tamper_rejection() -> None:
    token = create_access_token(username="Tony", role="engineering")
    claims = decode_access_token(token)
    assert claims == {"username": "Tony", "role": "engineering"}

    # Tamper payload signature
    parts = token.split(".")
    tampered = f"{parts[0]}.{parts[1]}.invalid_signature"
    with pytest.raises(HTTPException) as exc:
        decode_access_token(tampered)
    assert exc.value.status_code == 401


def test_jwt_rejects_expired_and_unknown_role() -> None:
    settings = get_settings()
    expired_payload = {
        "sub": "Tony",
        "role": "engineering",
        "iat": int((datetime.now(timezone.utc) - timedelta(hours=2)).timestamp()),
        "exp": int((datetime.now(timezone.utc) - timedelta(hours=1)).timestamp()),
    }
    expired_tok = jwt.encode(expired_payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)
    with pytest.raises(HTTPException) as exc:
        decode_access_token(expired_tok)
    assert exc.value.status_code == 401

    unknown_role_tok = create_access_token(username="Mallory", role="super_hacker")
    with pytest.raises(HTTPException) as exc2:
        decode_access_token(unknown_role_tok)
    assert exc2.value.status_code == 403

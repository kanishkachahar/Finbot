"""End-to-end FastAPI endpoint tests for auth, RBAC chat, history, errors, and audit logs."""

import json

from fastapi.testclient import TestClient

from tests.conftest import login_token


def test_health_endpoint(api_client: TestClient) -> None:
    resp = api_client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["indexed_chunks"] > 0


def test_login_and_me_endpoints(api_client: TestClient) -> None:
    bad = api_client.post("/auth/login", json={"username": "Sam", "password": "wrong"})
    assert bad.status_code == 401

    token = login_token(api_client, "Sam", "financepass")
    me = api_client.get("/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json() == {
        "username": "Sam",
        "role": "finance",
        "allowed_departments": ["finance", "general"],
    }


def test_chat_requires_authentication(api_client: TestClient) -> None:
    resp = api_client.post("/chat", json={"message": "What is our gross margin?"})
    assert resp.status_code == 401


def test_chat_session_followup_and_clear(api_client: TestClient) -> None:
    token = login_token(api_client, "Sam", "financepass")
    headers = {"Authorization": f"Bearer {token}"}

    r1 = api_client.post(
        "/chat",
        headers=headers,
        json={"message": "What was FinSolve's gross margin in 2024?", "session_id": "sess-1"},
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["role"] == "finance"
    assert any(s["department"] == "finance" for s in d1["sources"])

    # Short follow-up uses session history while still enforcing finance RBAC
    r2 = api_client.post(
        "/chat",
        headers=headers,
        json={"message": "And net margin?", "session_id": "sess-1"},
    )
    assert r2.status_code == 200
    assert r2.json()["role"] == "finance"

    clr = api_client.post("/chat/clear", params={"session_id": "sess-1"}, headers=headers)
    assert clr.status_code == 200
    assert clr.json()["status"] == "cleared"


def test_audit_log_records_queries(api_client: TestClient, tmp_path) -> None:
    token = login_token(api_client, "Bruce", "securepass")
    headers = {"Authorization": f"Bearer {token}"}
    resp = api_client.post(
        "/chat",
        headers=headers,
        json={"message": "What was the InstantWire Global Expansion ROI?"},
    )
    assert resp.status_code == 200

    audit_file = tmp_path / "audit.jsonl"
    assert audit_file.exists()
    lines = [json.loads(line) for line in audit_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) >= 1
    assert lines[-1]["username"] == "Bruce"
    assert lines[-1]["role"] == "marketing"
    assert lines[-1]["status"] == "allowed"

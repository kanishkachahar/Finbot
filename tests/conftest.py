"""Shared pytest fixtures for isolated Qdrant vector store and FastAPI TestClient."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Generator

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

os.environ.setdefault("LLM_PROVIDER", "extractive")

from app.audit import AuditLogger
from app.config import PROJECT_ROOT, get_settings
from app.ingest import run_ingestion
from app.main import app
from app.rag import set_qdrant_client


@pytest.fixture(scope="session")
def test_qdrant_client(tmp_path_factory: pytest.TempPathFactory) -> Generator[QdrantClient, None, None]:
    """Create an isolated in-memory Qdrant instance populated from data/ once per test session."""
    client = QdrantClient(":memory:")
    run_ingestion(data_dir=PROJECT_ROOT / "data", client=client)
    set_qdrant_client(client)
    yield client
    set_qdrant_client(None)
    client.close()


@pytest.fixture()
def api_client(
    test_qdrant_client: QdrantClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> TestClient:
    """Return a FastAPI TestClient using the isolated Qdrant client and a temp audit log."""
    monkeypatch.setenv("LLM_PROVIDER", "extractive")
    get_settings.cache_clear()
    settings = get_settings()
    audit_path = tmp_path / "audit.jsonl"
    monkeypatch.setattr("app.rag.get_audit_logger", lambda: AuditLogger(log_path=audit_path))
    _ = settings
    return TestClient(app)


def login_token(client: TestClient, username: str, password: str) -> str:
    """Authenticate a demo user and return the Bearer JWT."""
    resp = client.post("/auth/login", json={"username": username, "password": password})
    assert resp.status_code == 200, f"Login failed for {username}: {resp.text}"
    return resp.json()["access_token"]

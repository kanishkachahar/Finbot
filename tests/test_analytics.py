"""Tests for query routing, role-gated pandas analytics, column ACLs, and spec validation."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.analytics import (
    AnalyticsAccessError,
    AnalyticsQuerySpec,
    AnalyticsValidationError,
    FilterSpec,
    validate_and_execute_spec,
)
from app.rag import REFUSAL_MESSAGE
from app.router import route_query
from tests.conftest import login_token


def test_router_distinguishes_analytics_vs_rag() -> None:
    assert route_query("What is the average attendance by department?") == "analytics"
    assert route_query("How many employees are in Sales?") == "analytics"
    assert route_query("What is the total marketing spend in Q4?") == "analytics"
    assert route_query("Which employee has employee_id FINEMP1012?") == "rag"
    assert route_query("What is FinSolve's Git branching strategy?") == "rag"


def test_permitted_hr_and_finance_aggregations(api_client: TestClient) -> None:
    hr_tok = login_token(api_client, "Natasha", "hrpass123")
    r_att = api_client.post(
        "/chat",
        headers={"Authorization": f"Bearer {hr_tok}"},
        json={"message": "What is the average attendance by department?"},
    )
    assert r_att.status_code == 200
    body = r_att.json()
    assert "Analytics result from `hr_data.csv`" in body["answer"]
    assert "Finance" in body["answer"]
    assert body["sources"][0]["department"] == "hr"

    r_cnt = api_client.post(
        "/chat",
        headers={"Authorization": f"Bearer {hr_tok}"},
        json={"message": "How many employees are in Sales?"},
    )
    assert r_cnt.status_code == 200
    assert "count =" in r_cnt.json()["answer"]

    fin_tok = login_token(api_client, "Sam", "financepass")
    r_fin = api_client.post(
        "/chat",
        headers={"Authorization": f"Bearer {fin_tok}"},
        json={"message": "What is the total marketing spend in Q4?"},
    )
    assert r_fin.status_code == 200
    assert "650.00" in r_fin.json()["answer"]
    assert r_fin.json()["sources"][0]["department"] == "finance"


def test_cross_role_analytics_refused(api_client: TestClient) -> None:
    eng_tok = login_token(api_client, "Tony", "password123")
    for q in (
        "What is the average attendance by department?",
        "How many employees are in Sales?",
        "What is the total marketing spend in Q4?",
        "What is the average salary by department?",
    ):
        resp = api_client.post(
            "/chat",
            headers={"Authorization": f"Bearer {eng_tok}"},
            json={"message": q},
        )
        assert resp.status_code == 200
        assert resp.json()["answer"] == REFUSAL_MESSAGE
        assert resp.json()["sources"] == []


def test_column_acl_blocks_salary_even_if_table_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Column-level ACL rejects salary column for any role outside hr/c_level."""
    spec = AnalyticsQuerySpec(
        table="hr_employees",
        metric="mean",
        target_column="salary",
        group_by="department",
    )
    with pytest.raises(AnalyticsAccessError):
        validate_and_execute_spec(spec, role="engineering")

    # Even if a role had hr department table access, column ACL still restricts salary
    monkeypatch.setattr("app.analytics.get_allowed_departments", lambda r: ["hr", "general"])
    with pytest.raises(AnalyticsAccessError):
        validate_and_execute_spec(spec, role="finance")


def test_injected_specs_rejected() -> None:
    # Unknown column rejected
    bad_col = AnalyticsQuerySpec(table="hr_employees", metric="mean", target_column="nonexistent_col")
    with pytest.raises(AnalyticsValidationError):
        validate_and_execute_spec(bad_col, role="hr")

    # Unknown table rejected
    bad_tbl = AnalyticsQuerySpec(table="secret_users", metric="count")
    with pytest.raises(AnalyticsValidationError):
        validate_and_execute_spec(bad_tbl, role="c_level")

    # SQL / code injection patterns rejected at schema level
    with pytest.raises(ValidationError):
        AnalyticsQuerySpec(
            table="hr_employees",
            filters=[FilterSpec(column="department", op="==", value="Sales; DROP TABLE hr_employees")],
            metric="count",
        )
    with pytest.raises(ValidationError):
        AnalyticsQuerySpec(
            table="hr_employees",
            metric="sum",
            target_column="__import__('os').system('ls')",
        )

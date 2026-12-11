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
    # Bug B: "how many" / "total" alone without a table or column must stay on RAG
    assert route_query("How many days of casual leave are provided in the handbook?") == "rag"
    assert route_query("How many enterprise contracts did ABM secure?") == "rag"
    assert route_query("What was the total 2024 marketing budget?") == "rag"
    assert route_query("What is the total vendor_costs_musd across Q1 2024 and Q2 2024?") == "analytics"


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


def test_quarter_filter_normalization() -> None:
    ans_q2, cite_q2 = validate_and_execute_spec(
        AnalyticsQuerySpec(
            table="marketing_quarterly",
            filters=[FilterSpec(column="quarter", op="==", value="Q2 2024")],
            metric="sum",
            target_column="marketing_spend_musd",
        ),
        role="marketing",
    )
    assert "2.50" in ans_q2
    assert cite_q2.department == "marketing"

    ans_all, _ = validate_and_execute_spec(
        AnalyticsQuerySpec(
            table="finance_quarterly",
            filters=[
                FilterSpec(
                    column="quarter",
                    op="in",
                    value=["Q1 2024", "Q2 2024", "Q3 2024", "Q4 2024"],
                )
            ],
            metric="sum",
            target_column="net_income_musd",
        ),
        role="finance",
    )
    assert "1,150.00" in ans_all


def test_analytics_falls_back_to_rag_on_access_not_found_or_count_one(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.config import get_settings

    # 1. AnalyticsAccessError on a general-handbook question falls back to RAG instead of refusing
    alex_tok = login_token(api_client, "Alex", "generalpass")
    monkeypatch.setattr(
        "app.graph_flow.parse_analytics_spec_deterministic",
        lambda _q, _r: AnalyticsQuerySpec(
            table="hr_employees",
            metric="count",
            target_column="leave_balance",
        ),
    )
    r_access_fb = api_client.post(
        "/chat",
        headers={"Authorization": f"Bearer {alex_tok}"},
        json={"message": "Count the statutory maternity leave and sick leave entitlement in the employee handbook?"},
    )
    assert r_access_fb.status_code == 200
    assert "26 weeks" in r_access_fb.json()["answer"]
    assert any(s["source_file"] == "employee_handbook.md" for s in r_access_fb.json()["sources"])

    # 2. AnalyticsNotFoundError (0 rows) falls back to RAG
    sam_tok = login_token(api_client, "Sam", "financepass")
    monkeypatch.setattr(
        "app.graph_flow.parse_analytics_spec_deterministic",
        lambda _q, _r: AnalyticsQuerySpec(
            table="finance_quarterly",
            filters=[FilterSpec(column="quarter", op="==", value="Q9")],
            metric="sum",
            target_column="net_income_musd",
        ),
    )
    r_notfound_fb = api_client.post(
        "/chat",
        headers={"Authorization": f"Bearer {sam_tok}"},
        json={"message": "Sum FinSolve's Q1 2024 revenue and operating income?"},
    )
    assert r_notfound_fb.status_code == 200
    assert "$2.1 billion" in r_notfound_fb.json()["answer"]
    assert any(s["source_file"] == "quarterly_financial_report.md" for s in r_notfound_fb.json()["sources"])

    # 3. Trivial count == 1 falls back to RAG instead of returning "count = 1"
    bruce_tok = login_token(api_client, "Bruce", "securepass")
    monkeypatch.setattr(
        "app.graph_flow.parse_analytics_spec_deterministic",
        lambda _q, _r: AnalyticsQuerySpec(
            table="marketing_quarterly",
            filters=[FilterSpec(column="quarter", op="==", value="Q2 2024")],
            metric="count",
            target_column="customer_acquisition_target",
        ),
    )
    r_count1_fb = api_client.post(
        "/chat",
        headers={"Authorization": f"Bearer {bruce_tok}"},
        json={"message": "Count the Q2 2024 customer acquisition target and actuals in marketing_report_q2_2024?"},
    )
    assert r_count1_fb.status_code == 200
    assert "count = 1" not in r_count1_fb.json()["answer"]
    assert any("marketing_report_q2_2024" in s["source_file"] for s in r_count1_fb.json()["sources"])
    get_settings.cache_clear()


def test_superlative_summary_is_computed_and_table_kept() -> None:
    from app.analytics import superlative_summary

    pairs = [("A", 3.0), ("B", 14.0), ("C", 14.0), ("D", 1.0)]
    top = superlative_summary("Which office has the most employees?", pairs)
    assert top is not None and "**B**" in top and "**C**" in top and "14" in top
    low = superlative_summary("which has the fewest", pairs)
    assert low is not None and "**D**" in low and "(1)" in low
    assert superlative_summary("count by location", pairs) is None
    assert superlative_summary(None, pairs) is None
    assert superlative_summary("most and least", pairs) is None


def test_group_by_superlative_prepends_sentence_and_keeps_table() -> None:
    spec = AnalyticsQuerySpec(table="hr_employees", metric="count", group_by="location")
    plain, _ = validate_and_execute_spec(spec, role="hr")
    withq, _ = validate_and_execute_spec(spec, role="hr", query="Which office has the most employees?")
    assert withq.startswith("Highest value:")
    assert withq.endswith(plain)


def test_superlative_does_not_bypass_acl() -> None:
    spec = AnalyticsQuerySpec(table="hr_employees", metric="count", group_by="location")
    with pytest.raises(AnalyticsAccessError):
        validate_and_execute_spec(spec, role="engineering", query="which has the most")

"""Row-Level Security (RLS) metrics demo using PostgreSQL RLS or SQLite fallback."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List, Optional

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.pool import StaticPool

from app.config import get_settings
from app.rbac import get_allowed_departments

_SEED_ROWS: List[Dict[str, Any]] = [
    {"id": 1, "department": "general", "period": "2024-Q4", "metric_name": "employee_engagement_score", "metric_value": 84.50, "unit": "percent", "sensitivity": "general"},
    {"id": 2, "department": "general", "period": "2024-Q4", "metric_name": "active_office_locations", "metric_value": 4.00, "unit": "count", "sensitivity": "general"},
    {"id": 3, "department": "engineering", "period": "2024-Q4", "metric_name": "deployment_frequency_weekly", "metric_value": 42.00, "unit": "deploys_per_week", "sensitivity": "engineering"},
    {"id": 4, "department": "engineering", "period": "2024-Q4", "metric_name": "p99_api_latency_ms", "metric_value": 118.00, "unit": "ms", "sensitivity": "engineering"},
    {"id": 5, "department": "finance", "period": "2024-Q4", "metric_name": "quarterly_revenue_usd", "metric_value": 12450000.00, "unit": "USD", "sensitivity": "confidential"},
    {"id": 6, "department": "finance", "period": "2024-Q4", "metric_name": "operating_margin_pct", "metric_value": 21.40, "unit": "percent", "sensitivity": "confidential"},
    {"id": 7, "department": "hr", "period": "2024-Q4", "metric_name": "avg_base_salary_usd", "metric_value": 114200.00, "unit": "USD", "sensitivity": "restricted"},
    {"id": 8, "department": "hr", "period": "2024-Q4", "metric_name": "annual_attrition_rate_pct", "metric_value": 6.80, "unit": "percent", "sensitivity": "restricted"},
    {"id": 9, "department": "marketing", "period": "2024-Q4", "metric_name": "instantwire_campaign_roi_pct", "metric_value": 312.00, "unit": "percent", "sensitivity": "marketing"},
    {"id": 10, "department": "marketing", "period": "2024-Q4", "metric_name": "customer_acquisition_cost_usd", "metric_value": 415.00, "unit": "USD", "sensitivity": "marketing"},
]


@lru_cache(maxsize=1)
def _get_sqlite_demo_engine() -> Engine:
    """Create and seed an in-memory SQLite table mirroring sql/rls_demo.sql."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE department_kpis (
                    id INTEGER PRIMARY KEY,
                    department TEXT NOT NULL,
                    period TEXT NOT NULL,
                    metric_name TEXT NOT NULL,
                    metric_value REAL NOT NULL,
                    unit TEXT NOT NULL,
                    sensitivity TEXT NOT NULL
                )
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO department_kpis
                    (id, department, period, metric_name, metric_value, unit, sensitivity)
                VALUES
                    (:id, :department, :period, :metric_name, :metric_value, :unit, :sensitivity)
                """
            ),
            _SEED_ROWS,
        )
    return engine


def query_department_kpis(
    role: str,
    *,
    period: Optional[str] = None,
    database_url: Optional[str] = None,
    engine: Optional[Engine] = None,
) -> Dict[str, Any]:
    """
    Query department KPIs enforcing RBAC either via PostgreSQL RLS or parameterized SQLite fallback.

    On PostgreSQL (`DATABASE_URL=postgresql://...`), executes inside a transaction with
    `SET LOCAL ROLE finbot_reader` and `set_config('app.allowed_departments', ...)` so
    the database engine enforces `finbot_department_rls` natively.
    """
    allowed_depts = get_allowed_departments(role)
    db_url = (database_url if database_url is not None else get_settings().database_url).strip()

    if engine is None and db_url.startswith("postgresql"):
        active_engine = create_engine(db_url)
        backend = "postgresql_rls"
    elif engine is not None:
        active_engine = engine
        backend = "postgresql_rls" if active_engine.dialect.name == "postgresql" else "sqlite_fallback"
    else:
        active_engine = _get_sqlite_demo_engine()
        backend = "sqlite_fallback"

    params: Dict[str, Any] = {}
    if period:
        params["period"] = period.strip()

    rows: List[Dict[str, Any]] = []
    with active_engine.begin() as conn:
        if backend == "postgresql_rls":
            conn.execute(text("SET LOCAL ROLE finbot_reader"))
            conn.execute(
                text("SELECT set_config('app.allowed_departments', :depts, true)"),
                {"depts": ",".join(allowed_depts)},
            )
            where_clause = "WHERE period = :period" if period else ""
            sql = text(
                f"SELECT department, period, metric_name, metric_value, unit, sensitivity "
                f"FROM department_kpis {where_clause} ORDER BY id"
            )
            result = conn.execute(sql, params)
        else:
            dept_placeholders = ", ".join(f":d_{i}" for i in range(len(allowed_depts)))
            for i, d in enumerate(allowed_depts):
                params[f"d_{i}"] = d
            clauses = [f"department IN ({dept_placeholders})"]
            if period:
                clauses.append("period = :period")
            where_clause = "WHERE " + " AND ".join(clauses)
            sql = text(
                f"SELECT department, period, metric_name, metric_value, unit, sensitivity "
                f"FROM department_kpis {where_clause} ORDER BY id"
            )
            result = conn.execute(sql, params)

        allowed_set = set(allowed_depts)
        for rec in result.mappings():
            dept = str(rec["department"])
            if dept not in allowed_set:
                continue
            rows.append(
                {
                    "department": dept,
                    "period": str(rec["period"]),
                    "metric_name": str(rec["metric_name"]),
                    "metric_value": float(rec["metric_value"]),
                    "unit": str(rec["unit"]),
                    "sensitivity": str(rec["sensitivity"]),
                }
            )

    return {
        "role": role,
        "allowed_departments": allowed_depts,
        "backend": backend,
        "row_count": len(rows),
        "rows": rows,
    }

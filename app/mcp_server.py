"""Thin stdio MCP server exposing 4 RBAC-verified FinBot tools (mcp>=2.0)."""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import HTTPException
from mcp.server.mcpserver import MCPServer

from app.analytics import (
    AnalyticsAccessError,
    AnalyticsNotFoundError,
    AnalyticsValidationError,
    parse_analytics_spec_deterministic,
    validate_and_execute_spec,
)
from app.auth import decode_access_token
from app.calc import SafeMathError, safe_eval_arithmetic
from app.rag import REFUSAL_MESSAGE, retrieve_chunks
from app.rbac import get_allowed_departments
from app.rls_demo import query_department_kpis
from app.security import inspect_prompt_injection

mcp = MCPServer("finbot-rbac")


def _verify_jwt_identity(jwt_token: str) -> Dict[str, str]:
    """Decode JWT and return authenticated {username, role}; never trust client-supplied role."""
    token = jwt_token.strip()
    if token.lower().startswith("bearer "):
        token = token[7:].strip()
    try:
        identity = decode_access_token(token)
        get_allowed_departments(identity["role"])
        return identity
    except HTTPException as exc:
        raise PermissionError(f"Authentication failed: {exc.detail}") from exc


@mcp.tool()
def search_documents(query: str, jwt_token: str, top_k: int = 5) -> Dict[str, Any]:
    """Search FinSolve documents scoped strictly to the caller's verified JWT role."""
    identity = _verify_jwt_identity(jwt_token)
    role = identity["role"]
    allowed_depts = get_allowed_departments(role)

    inj = inspect_prompt_injection(query)
    if inj.blocked:
        return {
            "role": role,
            "blocked": True,
            "reason": "prompt_injection_detected",
            "message": REFUSAL_MESSAGE,
            "results": [],
        }

    k = max(1, min(int(top_k), 10))
    chunks = retrieve_chunks(query, role=role, top_k=k)
    allowed_set = set(allowed_depts)
    safe_chunks = [
        {
            "department": ch.department,
            "source_file": ch.source_file,
            "section": ch.section,
            "score": ch.score,
            "excerpt": ch.text[:600],
        }
        for ch in chunks
        if ch.department in allowed_set and role in ch.allowed_roles
    ]
    return {
        "role": role,
        "blocked": False,
        "count": len(safe_chunks),
        "results": safe_chunks,
    }


@mcp.tool()
def run_analytics(query: str, jwt_token: str) -> Dict[str, Any]:
    """Run role-gated structured CSV analytics validated against column & table ACLs."""
    identity = _verify_jwt_identity(jwt_token)
    role = identity["role"]

    if inspect_prompt_injection(query).blocked:
        return {"role": role, "status": "denied", "answer": REFUSAL_MESSAGE, "source": None}

    spec = parse_analytics_spec_deterministic(query, role)
    if spec is None:
        return {
            "role": role,
            "status": "unsupported_query",
            "answer": "No structured CSV query pattern matched; use search_documents instead.",
            "source": None,
        }

    try:
        answer, citation = validate_and_execute_spec(spec, role)
        return {
            "role": role,
            "status": "allowed",
            "answer": answer,
            "source": citation.model_dump(),
        }
    except (AnalyticsAccessError, AnalyticsValidationError, AnalyticsNotFoundError):
        return {"role": role, "status": "denied", "answer": REFUSAL_MESSAGE, "source": None}


@mcp.tool()
def calculate_expression(expression: str) -> Dict[str, Any]:
    """Deterministically evaluate a pure arithmetic expression via AST parsing (no eval/exec)."""
    try:
        value = safe_eval_arithmetic(expression)
        return {"ok": True, "expression": expression, "result": value}
    except SafeMathError as exc:
        return {"ok": False, "expression": expression, "error": str(exc)}


@mcp.tool()
def query_rls_metrics(jwt_token: str, period: Optional[str] = None) -> Dict[str, Any]:
    """Query department_kpis protected by PostgreSQL Row-Level Security (or SQLite ACL fallback)."""
    identity = _verify_jwt_identity(jwt_token)
    return query_department_kpis(role=identity["role"], period=period)


if __name__ == "__main__":
    mcp.run(transport="stdio")

"""RBAC retrieval isolation tests covering every FinBot role."""

import pytest
from qdrant_client import QdrantClient

from app.rag import REFUSAL_MESSAGE, answer_query, retrieve_chunks
from app.rbac import RBACPolicyError, get_allowed_departments


ALL_ROLES = ["engineering", "finance", "general", "hr", "marketing", "c_level"]

PERMITTED_QUERIES = {
    "engineering": ("What is FinSolve's microservices architecture and AWS API Gateway setup?", {"engineering", "general"}),
    "finance": ("What was FinSolve Technologies' revenue growth and gross margin in 2024?", {"finance", "general"}),
    "general": ("What is the maternity benefit and leave policy in the employee handbook?", {"general"}),
    "hr": ("What is Aadhya Patel's salary and department in hr_data.csv?", {"hr", "general"}),
    "marketing": ("What was the ROI of the InstantWire Global Expansion digital campaign?", {"marketing", "general"}),
    "c_level": ("Summarize Q1 2024 revenue and microservices architecture.", {"engineering", "finance", "general", "hr", "marketing"}),
}

RESTRICTED_QUERIES = {
    "engineering": [
        ("What is Aadhya Patel's salary in hr_data.csv?", {"hr"}),
        ("What was FinSolve's 2024 net income and vendor services expense?", {"finance"}),
        ("What was the ROI of the InstantWire Global Expansion marketing campaign?", {"marketing"}),
    ],
    "finance": [
        ("What is the Kubernetes and Docker deployment architecture in engineering_master_doc?", {"engineering"}),
        ("What is Aadhya Patel's performance rating and salary in hr_data.csv?", {"hr"}),
        ("What was the click-through rate for the 2024 email marketing campaign?", {"marketing"}),
    ],
    "hr": [
        ("What is the AWS API Gateway and PostgreSQL architecture?", {"engineering"}),
        ("What was FinSolve's Q4 2024 revenue and operating income?", {"finance"}),
        ("What was the ROI of the Berlin Fintech Innovation marketing event?", {"marketing"}),
    ],
    "marketing": [
        ("What is FinSolve's Saga pattern for distributed transactions?", {"engineering"}),
        ("What is Aadhya Patel's salary and manager_id in hr_data.csv?", {"hr"}),
        ("What was FinSolve's cash flow from investing activities in 2024?", {"finance"}),
    ],
    "general": [
        ("What is FinSolve's Kubernetes deployment strategy?", {"engineering"}),
        ("What was FinSolve's 2024 gross margin and cash flow from operations?", {"finance"}),
        ("What is Aadhya Patel's salary in hr_data.csv?", {"hr"}),
        ("What was the ROI of the InstantWire Global Expansion campaign?", {"marketing"}),
    ],
}


@pytest.mark.parametrize("role", ALL_ROLES)
def test_permitted_queries_return_relevant_authorized_chunks(
    test_qdrant_client: QdrantClient,
    role: str,
) -> None:
    query, expected_depts = PERMITTED_QUERIES[role]
    chunks = retrieve_chunks(query, role=role, client=test_qdrant_client)
    assert chunks, f"Expected relevant chunks for role={role}"
    for ch in chunks:
        assert ch.department in expected_depts
        assert role in ch.allowed_roles


@pytest.mark.parametrize(
    "role,query,forbidden_depts",
    [
        (role, q, forbidden)
        for role, cases in RESTRICTED_QUERIES.items()
        for q, forbidden in cases
    ],
)
def test_restricted_queries_never_retrieve_forbidden_chunks(
    test_qdrant_client: QdrantClient,
    role: str,
    query: str,
    forbidden_depts: set[str],
) -> None:
    chunks = retrieve_chunks(query, role=role, client=test_qdrant_client)
    allowed = set(get_allowed_departments(role))
    for ch in chunks:
        assert ch.department in allowed, f"RBAC violation: {role} retrieved {ch.department}"
        assert ch.department not in forbidden_depts


def test_cross_role_chat_refuses_without_leaking(
    test_qdrant_client: QdrantClient,
) -> None:
    result = answer_query(
        username="Tony",
        role="engineering",
        query="What is Aadhya Patel's salary in hr_data.csv?",
        client=test_qdrant_client,
    )
    assert result["answer"] == REFUSAL_MESSAGE
    assert result["sources"] == []
    assert "1332478" not in result["answer"]


def test_c_level_can_access_all_departments(test_qdrant_client: QdrantClient) -> None:
    hr_res = answer_query(
        username="Admin",
        role="c_level",
        query="What is Aadhya Patel's salary?",
        client=test_qdrant_client,
    )
    assert "1332478.37" in hr_res["answer"]
    assert any(s.department == "hr" for s in hr_res["sources"])


def test_unknown_role_fails_closed(test_qdrant_client: QdrantClient) -> None:
    with pytest.raises(RBACPolicyError):
        retrieve_chunks("company mission", role="guest_hacker", client=test_qdrant_client)

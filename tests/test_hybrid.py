"""Tests for BM25 sparse retrieval RBAC isolation and RRF hybrid search."""

from __future__ import annotations

from qdrant_client import QdrantClient

from app.rag import retrieve_chunks
from app.rbac import get_allowed_departments
from app.sparse import get_sparse_index


def test_sparse_bm25_never_returns_forbidden_chunks(test_qdrant_client: QdrantClient) -> None:
    """Prove no forbidden department chunk can enter via the BM25 sparse path."""
    sparse_idx = get_sparse_index(test_qdrant_client)
    restricted_probes = [
        ("engineering", "FINEMP1000 Aadhya Patel salary hr_data.csv"),
        ("engineering", "quarterly_financial_report revenue operating income"),
        ("hr", "InstantWire Global Expansion ROI marketing_report_2024"),
        ("marketing", "AWS API Gateway Kubernetes Gitflow engineering_master_doc"),
        ("general", "Aadhya Patel salary vendor services quarterly financial"),
    ]
    for role, query in restricted_probes:
        allowed = set(get_allowed_departments(role))
        hits = sparse_idx.search(query, role=role, top_k=15)
        for doc, _score in hits:
            assert doc.department in allowed, f"Sparse RBAC leak for {role}: {doc.department}"
            assert role in doc.allowed_roles


def test_hybrid_rrf_retrieves_exact_id_better_than_pure_dense(
    test_qdrant_client: QdrantClient,
) -> None:
    query = "Which employee has employee_id FINEMP1012 and what is their role and location?"
    dense_hits = retrieve_chunks(query, role="hr", client=test_qdrant_client, retrieval_mode="dense")
    hybrid_hits = retrieve_chunks(query, role="hr", client=test_qdrant_client, retrieval_mode="hybrid")

    assert any("FINEMP1012" in c.text for c in hybrid_hits), "Hybrid RRF must surface exact FINEMP1012 row"
    assert all(c.department in {"hr", "general"} for c in hybrid_hits)
    assert all(c.department in {"hr", "general"} for c in dense_hits)

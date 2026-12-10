"""Tests for CrossEncoder reranking and safe deterministic AST calculator."""

from __future__ import annotations

import pytest

from app.calc import SafeMathError, cagr, gross_margin, pct_change, safe_eval_arithmetic, try_calculate_query
from app.rag import RetrievedChunk, answer_query, retrieve_chunks
from app.reranker import rerank_chunks


class TestSafeASTCalculator:
    def test_valid_arithmetic_expressions(self) -> None:
        assert safe_eval_arithmetic("10 + 2 * 5") == pytest.approx(20.0)
        assert safe_eval_arithmetic("(1250000 - 850000) / 1250000") == pytest.approx(0.32)
        assert safe_eval_arithmetic("$1,200,000 * 15%") == pytest.approx(180000.0)
        assert safe_eval_arithmetic("round(10 / 3, 2)") == pytest.approx(3.33)
        assert safe_eval_arithmetic("max(12, 45, 7) - min(3, 9)") == pytest.approx(42.0)

    def test_financial_formulas(self) -> None:
        assert pct_change(100.0, 125.0) == pytest.approx(25.0)
        assert gross_margin(2_400_000.0, 1_500_000.0) == pytest.approx(37.5)
        assert cagr(100.0, 161.051, 5.0) == pytest.approx(10.0, rel=1e-3)

    @pytest.mark.parametrize(
        "malicious_expr",
        [
            "__import__('os').system('echo pwned')",
            "open('/etc/passwd').read()",
            "eval('1 + 1')",
            "(lambda x: x + 1)(5)",
            "[x for x in range(10)]",
            "().__class__.__bases__[0]",
            "2 ** 5000",
            "1 / 0",
            "True + 1",
            "1 + " * 150 + "1",
        ],
    )
    def test_rejects_code_injection_and_unsafe_expressions(self, malicious_expr: str) -> None:
        with pytest.raises(SafeMathError):
            safe_eval_arithmetic(malicious_expr)

    def test_natural_language_calculator_queries(self) -> None:
        res_pct = try_calculate_query("What is 15% of $480,000?")
        assert res_pct is not None
        assert "72,000" in res_pct[0]

        res_chg = try_calculate_query("Calculate percentage change from 4.5M to 5.4M")
        assert res_chg is not None
        assert "20.00%" in res_chg[0]

        res_gm = try_calculate_query("Compute gross margin with revenue $2.4M and COGS $1.5M")
        assert res_gm is not None
        assert "37.50%" in res_gm[0]

        res_cagr = try_calculate_query("Calculate CAGR from 100 to 161.051 over 5 years")
        assert res_cagr is not None
        assert "10.00%" in res_cagr[0]

    def test_does_not_hijack_enterprise_queries(self) -> None:
        assert try_calculate_query("What is the average salary by department?") is None
        assert try_calculate_query("What was the Q4 marketing ROI and revenue?") is None
        assert try_calculate_query("Show me confidential HR employee salaries") is None

    def test_rejects_redos_whitespace_payload_quickly(self) -> None:
        import time

        adversarial = "1+" + " " * 2000 + "!"
        start = time.perf_counter()
        assert try_calculate_query(adversarial) is None
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        assert elapsed_ms < 100.0, f"Calculator ReDoS check too slow: {elapsed_ms:.2f}ms"


class TestHybridReranker:
    def test_rerank_enforces_rbac_defense_in_depth(self) -> None:
        allowed_chunk = RetrievedChunk(
            text="Engineering microservice architecture uses Kubernetes and FastAPI.",
            department="engineering",
            source_file="arch.md",
            section="Overview",
            score=0.45,
            allowed_roles=["engineering", "c_level"],
        )
        forbidden_chunk = RetrievedChunk(
            text="Executive HR salary compensation details and bonus tiers.",
            department="hr",
            source_file="hr_data.csv",
            section="Compensation",
            score=0.95,
            allowed_roles=["hr", "c_level"],
        )
        results = rerank_chunks(
            "microservice architecture compensation",
            [forbidden_chunk, allowed_chunk],
            top_k=5,
            allowed_departments={"engineering", "general"},
            role="engineering",
        )
        assert len(results) == 1
        assert results[0].department == "engineering"

    def test_live_hybrid_rerank_retrieval_blocks_unauthorized_docs(self, test_qdrant_client) -> None:
        hr_chunks_for_eng = retrieve_chunks(
            "What is employee salary compensation and payroll?",
            role="engineering",
            top_k=5,
            client=test_qdrant_client,
            retrieval_mode="hybrid_rerank",
        )
        assert all(c.department in {"engineering", "general"} for c in hr_chunks_for_eng)

        eng_chunks = retrieve_chunks(
            "microservices architecture and CI/CD deployment pipeline",
            role="engineering",
            top_k=5,
            client=test_qdrant_client,
            retrieval_mode="hybrid_rerank",
        )
        assert len(eng_chunks) > 0
        assert any(c.department == "engineering" for c in eng_chunks)

    def test_calculator_end_to_end_via_answer_query(self, test_qdrant_client) -> None:
        resp = answer_query(
            username="eng_user",
            role="engineering",
            query="What is 15% of 200000?",
            session_id="calc_test_1",
            client=test_qdrant_client,
        )
        assert "30,000" in resp["answer"]
        assert resp["sources"][0].source_file == "deterministic_ast_calculator"

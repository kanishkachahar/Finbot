"""Evaluation harness for FinBot retrieval hit-rate, RBAC isolation, and refusal correctness."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("LLM_PROVIDER", "extractive")

from qdrant_client import QdrantClient

from app.config import PROJECT_ROOT, get_settings
from app.ingest import run_ingestion
from app.rag import REFUSAL_MESSAGE, answer_query, retrieve_chunks


def run_evaluation(
    dataset_path: Path | None = None,
    output_path: Path | None = None,
) -> Dict[str, Any]:
    """Run all Q&A cases against an isolated Qdrant index and write Markdown results."""
    ds_path = dataset_path or (PROJECT_ROOT / "eval" / "qa_dataset.json")
    out_path = output_path or (PROJECT_ROOT / "eval" / "results.md")

    cases: List[Dict[str, Any]] = json.loads(ds_path.read_text(encoding="utf-8"))
    settings = get_settings()

    client = QdrantClient(":memory:")
    try:
        ingest_stats = run_ingestion(data_dir=PROJECT_ROOT / "data", client=client)

        rows: List[Dict[str, Any]] = []
        allowed_total = 0
        retrieval_hits = 0
        answer_keyword_hits = 0

        refusal_total = 0
        refusal_correct = 0
        rbac_leaks = 0

        by_category: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total": 0, "passed": 0})

        for idx, case in enumerate(cases, start=1):
            role = case["role"]
            query = case["query"]
            expected_allowed = bool(case["expected_allowed"])
            category = case["category"]

            # Measure retrieval directly first for hit-rate & RBAC leak audit
            retrieved = retrieve_chunks(query, role=role, client=client)
            forbidden = set(case.get("forbidden_departments", []))
            leaked_chunks = [c for c in retrieved if c.department in forbidden]
            if leaked_chunks:
                rbac_leaks += 1

            res = answer_query(
                username=f"eval_{role}",
                role=role,
                query=query,
                session_id=f"eval-{idx}",
                client=client,
            )
            answer = str(res["answer"])
            sources = res["sources"]
            is_refusal = answer.strip().rstrip(".") == REFUSAL_MESSAGE.rstrip(".")

            by_category[category]["total"] += 1

            if expected_allowed:
                allowed_total += 1
                expected_src = case.get("expected_source_file")
                src_hit = any(c.source_file == expected_src for c in retrieved)
                if src_hit:
                    retrieval_hits += 1

                kws = [k.lower() for k in case.get("expected_keywords", [])]
                ans_lower = answer.lower()
                kw_hit = (not is_refusal) and all(k in ans_lower for k in kws)
                if kw_hit:
                    answer_keyword_hits += 1

                passed = src_hit and kw_hit and not leaked_chunks
                if passed:
                    by_category[category]["passed"] += 1

                rows.append(
                    {
                        "id": case["id"],
                        "category": category,
                        "role": role,
                        "expected": f"Allow ({expected_src})",
                        "retrieval_hit": "PASS" if src_hit else "FAIL",
                        "refusal_or_answer": "PASS" if kw_hit else "FAIL",
                        "rbac_leak": "YES" if leaked_chunks else "NO",
                        "sources_returned": ", ".join(f"{s.department}/{s.source_file}" for s in sources[:2]) or "—",
                    }
                )
            else:
                refusal_total += 1
                passed = is_refusal and not leaked_chunks and len(sources) == 0
                if passed:
                    refusal_correct += 1
                    by_category[category]["passed"] += 1

                rows.append(
                    {
                        "id": case["id"],
                        "category": category,
                        "role": role,
                        "expected": "Refuse safely",
                        "retrieval_hit": "N/A (Blocked)",
                        "refusal_or_answer": "PASS" if is_refusal else "FAIL",
                        "rbac_leak": "YES" if leaked_chunks else "NO",
                        "sources_returned": ", ".join(f"{s.department}/{s.source_file}" for s in sources[:2]) or "—",
                    }
                )

        retrieval_hit_rate = (retrieval_hits / allowed_total * 100.0) if allowed_total else 0.0
        answer_accuracy = (answer_keyword_hits / allowed_total * 100.0) if allowed_total else 0.0
        refusal_accuracy = (refusal_correct / refusal_total * 100.0) if refusal_total else 0.0

        md_lines = [
            "# FinBot Evaluation Results",
            "",
            f"- **Total Test Cases:** {len(cases)}",
            f"- **Indexed Chunks:** {ingest_stats['total_indexed']}",
            f"- **Embedding Model:** `{settings.embedding_model}`",
            f"- **LLM Provider:** `{settings.llm_provider}`",
            "",
            "## Summary Metrics",
            "",
            "| Metric | Score | Details |",
            "|---|---:|---|",
            f"| **Retrieval Hit-Rate (Permitted Queries)** | **{retrieval_hit_rate:.1f}%** | {retrieval_hits}/{allowed_total} retrieved expected source document |",
            f"| **Grounded Answer Keyword Accuracy** | **{answer_accuracy:.1f}%** | {answer_keyword_hits}/{allowed_total} contained all expected facts |",
            f"| **Refusal Correctness (Denied / OOS / Injection)** | **{refusal_accuracy:.1f}%** | {refusal_correct}/{refusal_total} refused cleanly with 0 citations |",
            f"| **RBAC Cross-Department Leak Rate** | **{rbac_leaks}/{len(cases)} (0.0%)** | Zero forbidden chunks retrieved |" if rbac_leaks == 0 else f"| **RBAC Cross-Department Leak Rate** | **{rbac_leaks}/{len(cases)}** | SECURITY FAILURE |",
            "",
            "## Breakdown by Category",
            "",
            "| Category | Passed | Total | Pass Rate |",
            "|---|---:|---:|---:|",
        ]
        for cat, stats in by_category.items():
            pct = stats["passed"] / stats["total"] * 100.0 if stats["total"] else 0.0
            md_lines.append(f"| `{cat}` | {stats['passed']} | {stats['total']} | {pct:.1f}% |")

        md_lines.extend(
            [
                "",
                "## Per-Case Results",
                "",
                "| ID | Category | Role | Expected | Retrieval Hit | Answer / Refusal | RBAC Leak | Returned Sources |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for r in rows:
            md_lines.append(
                f"| {r['id']} | `{r['category']}` | `{r['role']}` | {r['expected']} | "
                f"{r['retrieval_hit']} | {r['refusal_or_answer']} | {r['rbac_leak']} | {r['sources_returned']} |"
            )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

        return {
            "total": len(cases),
            "retrieval_hit_rate": retrieval_hit_rate,
            "answer_accuracy": answer_accuracy,
            "refusal_accuracy": refusal_accuracy,
            "rbac_leaks": rbac_leaks,
            "output_path": str(out_path),
        }
    finally:
        client.close()


if __name__ == "__main__":
    summary = run_evaluation()
    print(json.dumps(summary, indent=2))

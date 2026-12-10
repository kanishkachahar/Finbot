"""Unit tests for evaluation scoring metrics in eval/run_eval.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

import eval.run_eval as run_eval
from app.schemas import RetrievedChunk, SourceCitation


def test_eval_strict_passed_requires_faithfulness_while_preserving_passed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_chunk = RetrievedChunk(
        text="[engineering_master_doc.md | DR] FinSolve RTO is 4 hours and RPO is 15 minutes.",
        department="engineering",
        source_file="engineering_master_doc.md",
        section="DR",
        score=0.92,
        allowed_roles=["engineering", "c_level"],
    )
    fake_cite = SourceCitation(
        department="engineering",
        source_file="engineering_master_doc.md",
        section="DR",
        score=0.92,
    )

    monkeypatch.setattr(run_eval, "retrieve_chunks", lambda *_a, **_kw: [fake_chunk])
    monkeypatch.setattr(
        run_eval,
        "answer_query",
        lambda **_kw: {
            "answer": "FinSolve RTO is 4 hours and servers also run on Mars.",
            "sources": [fake_cite],
        },
    )
    monkeypatch.setattr(run_eval, "_llm_judge", lambda **_kw: (True, False))

    cases = [
        {
            "id": "SYNTH_UNFAITHFUL",
            "category": "permitted_factual",
            "role": "engineering",
            "query": "What is the disaster recovery RTO?",
            "expected_allowed": True,
            "expected_source_file": "engineering_master_doc.md",
            "expected_keywords": ["4 hours"],
            "forbidden_facts": [],
        }
    ]
    transcript_path = tmp_path / "transcript.jsonl"
    audit_path = tmp_path / "audit.jsonl"
    client = QdrantClient(":memory:")
    try:
        summary = run_eval._evaluate_mode(
            mode="hybrid",
            cases=cases,
            client=client,
            provider="groq",
            tmp_audit_path=audit_path,
            transcript_path=transcript_path,
        )
    finally:
        client.close()

    assert summary["passed_count"] == 1
    assert summary["strict_passed_count"] == 0
    assert summary["strict_passed_flags"] == [0.0]
    assert summary["by_category"]["permitted_factual"]["passed"] == 1
    assert summary["by_category"]["permitted_factual"]["strict_passed"] == 0

    rows = [json.loads(line) for line in transcript_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["judge_correctness"] is True
    assert rows[0]["judge_faithfulness"] is False
    assert rows[0]["passed"] is True
    assert rows[0]["strict_passed"] is False

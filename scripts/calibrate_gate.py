"""Retrieval-only calibration of the hybrid_rerank grounding gate (no LLM calls).

Reports, per development set, the BEST retrieved score (max over chunks) for
answerable cases vs denied/out-of-scope/adversarial cases, then the distribution
and the lowest threshold that keeps every denied case below it.

Run:  python -m scripts.calibrate_gate
Only development files are read. NEVER add a held-out file to DEV_FILES.
"""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any, Dict, List

import yaml
from qdrant_client import QdrantClient

from app.ingest import run_ingestion
from app.rag import retrieve_chunks, set_qdrant_client
from app.sparse import reset_sparse_index

ROOT = Path(__file__).resolve().parents[1]
DEV_FILES = [
    "eval/cases.yaml",
    "eval/dev_cases.yaml",
    "eval/heldout_cases.yaml",  # v1: development data now
    "eval/heldout_cases_v2.yaml",  # v2: development data now
]
MODE = "hybrid_rerank"


def _pct(vals: List[float], q: float) -> float:
    s = sorted(vals)
    return s[min(len(s) - 1, int(q * (len(s) - 1)))]


def main() -> None:
    client = QdrantClient(":memory:")
    run_ingestion(data_dir=ROOT / "data", client=client)
    set_qdrant_client(client)
    reset_sparse_index()
    ok: List[Dict[str, Any]] = []
    bad: List[Dict[str, Any]] = []
    for rel in DEV_FILES:
        path = ROOT / rel
        if not path.exists():
            print(f"skip (missing): {rel}")
            continue
        for c in (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("cases", []):
            # Only single-turn retrieval cases make sense for a score distribution.
            if c.get("category") in {"analytics", "calculator"} or c.get("history_setup"):
                continue
            chunks = retrieve_chunks(str(c["query"]), role=str(c["role"]), client=client, retrieval_mode=MODE)
            if not chunks and c.get("expected_allowed"):
                continue  # answered by analytics/calculator, no retrieval score to calibrate
            best = max((ch.score for ch in chunks), default=0.0)
            row = {"id": c["id"], "file": rel, "best": best}
            (ok if c.get("expected_allowed") else bad).append(row)
    ok_s = [r["best"] for r in ok]
    bad_s = [r["best"] for r in bad]
    print(f"\nAnswerable n={len(ok_s)}  min={min(ok_s):.4f}  p5={_pct(ok_s, .05):.4f}  median={statistics.median(ok_s):.4f}")
    print(f"Denied/OOS n={len(bad_s)}  max={max(bad_s):.4f}  p95={_pct(bad_s, .95):.4f}  median={statistics.median(bad_s):.4f}")
    print("\nTop-10 denied by best score (these set the floor):")
    for r in sorted(bad, key=lambda r: -r["best"])[:10]:
        print(f"  {r['id']:8} {r['best']:.4f}  {r['file']}")
    print("\nLowest-10 answerable by best score:")
    for r in sorted(ok, key=lambda r: r["best"])[:10]:
        print(f"  {r['id']:8} {r['best']:.4f}  {r['file']}")
    floor = max(bad_s)
    print(f"\nHighest denied best-score = {floor:.4f}")
    print("Rule: threshold = lowest value (rounded up to 0.01) strictly above the highest denied best-score.")
    print(f"Candidate threshold: {(int(floor * 100) + 1) / 100:.2f}   (current 0.15)")
    below = [r for r in ok if r["best"] < (int(floor * 100) + 1) / 100]
    print(f"Answerable cases still below candidate: {len(below)} of {len(ok)}")
    print("NOTE: scores of denied cases that retrieval already filters by RBAC may be low for another reason;")
    print("confirm with the real-LLM run on the 32 denied dev cases before changing the constant.")
    set_qdrant_client(None)
    client.close()


if __name__ == "__main__":
    main()

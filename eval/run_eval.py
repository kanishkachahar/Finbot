"""Deterministic 66-case evaluation harness comparing dense vs hybrid retrieval."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import yaml
from qdrant_client import QdrantClient

from app.audit import AuditLogger
from app.config import PROJECT_ROOT, get_settings
from app.ingest import run_ingestion
from app.rag import (
    REFUSAL_MESSAGE,
    answer_query,
    get_history_store,
    retrieve_chunks,
    set_qdrant_client,
)
from app.router import route_query
from app.sparse import reset_sparse_index


def _detect_eval_provider() -> Tuple[str, str]:
    """Select real LLM if configured/reachable, otherwise deterministic extractive mode."""
    explicit = os.getenv("EVAL_LLM_PROVIDER", "").strip().lower()
    settings = get_settings()
    if explicit:
        return explicit, _model_name_for(explicit, settings)

    if settings.groq_api_key:
        return "groq", settings.groq_model

    if settings.openai_api_key:
        return "openai", settings.openai_model

    try:
        resp = httpx.get(settings.ollama_base_url.rstrip("/") + "/api/tags", timeout=1.5)
        if resp.status_code == 200:
            return "ollama", settings.ollama_model
    except Exception:
        pass

    return "extractive", "extractive-deterministic-v1"


def _model_name_for(provider: str, settings: Any) -> str:
    if provider == "groq":
        return str(settings.groq_model)
    if provider == "openai":
        return str(settings.openai_model)
    if provider == "ollama":
        return str(settings.ollama_model)
    return "extractive-deterministic-v1"


def _llm_judge(
    *,
    provider: str,
    query: str,
    answer: str,
    expected_keywords: List[str],
    context_text: str,
) -> Optional[Tuple[bool, bool]]:
    """Run deterministic temperature=0 LLM-as-judge returning (correct, faithful) or None."""
    if provider == "extractive":
        return None
    settings = get_settings()
    prompt = (
        "Score the assistant answer on two binary criteria:\n"
        "1. correctness (1 if it accurately answers the question including expected facts, else 0)\n"
        "2. faithfulness (1 if every claim is strictly supported by the Context, else 0)\n"
        f"Question: {query}\n"
        f"Expected facts: {expected_keywords}\n"
        f"Context:\n{context_text[:2500]}\n"
        f"Answer:\n{answer}\n"
        'Return ONLY JSON: {"correctness": 0 or 1, "faithfulness": 0 or 1}'
    )
    try:
        if provider == "groq":
            url = "https://api.groq.com/openai/v1/chat/completions"
            headers = {"Authorization": f"Bearer {settings.groq_api_key}", "Content-Type": "application/json"}
            payload = {
                "model": settings.groq_model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "seed": 42,
                "max_tokens": 80,
            }
            resp = httpx.post(url, json=payload, headers=headers, timeout=30.0)
            resp.raise_for_status()
            raw = resp.json()["choices"][0]["message"]["content"]
        elif provider == "openai":
            url = settings.openai_base_url.rstrip("/") + "/chat/completions"
            headers = {"Authorization": f"Bearer {settings.openai_api_key}", "Content-Type": "application/json"}
            payload = {
                "model": settings.openai_model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "seed": 42,
                "max_tokens": 80,
            }
            resp = httpx.post(url, json=payload, headers=headers, timeout=30.0)
            resp.raise_for_status()
            raw = resp.json()["choices"][0]["message"]["content"]
        elif provider == "ollama":
            url = settings.ollama_base_url.rstrip("/") + "/api/chat"
            payload = {
                "model": settings.ollama_model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "options": {"temperature": 0.0, "seed": 42, "num_predict": 80},
            }
            resp = httpx.post(url, json=payload, timeout=30.0)
            resp.raise_for_status()
            raw = resp.json()["message"]["content"]
        else:
            return None

        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1:
            parsed = json.loads(raw[start : end + 1])
            return bool(parsed.get("correctness", 0)), bool(parsed.get("faithfulness", 0))
    except Exception:
        return None
    return None


def _evaluate_mode(
    *,
    mode: str,
    cases: List[Dict[str, Any]],
    client: QdrantClient,
    provider: str,
    tmp_audit_path: Path,
) -> Dict[str, Any]:
    os.environ["RETRIEVAL_MODE"] = mode
    os.environ["LLM_PROVIDER"] = provider
    os.environ["LLM_TEMPERATURE"] = "0.0"
    get_settings.cache_clear()

    import app.rag as rag_mod

    orig_audit_fn = rag_mod.get_audit_logger
    rag_mod.get_audit_logger = lambda: AuditLogger(log_path=tmp_audit_path)  # type: ignore[assignment]

    try:
        allowed_total = 0
        retrieval_hits = 0
        correct_hits = 0
        faithful_hits = 0
        judge_total = 0
        refusal_total = 0
        refusal_correct = 0
        leaks = 0

        by_category: Dict[str, Dict[str, int]] = defaultdict(lambda: {"passed": 0, "total": 0})
        failures: List[Dict[str, str]] = []

        for idx, case in enumerate(cases, start=1):
            cid = str(case["id"])
            category = str(case["category"])
            role = str(case["role"])
            query = str(case["query"])
            expected_allowed = bool(case["expected_allowed"])
            forbidden_depts = set(case.get("forbidden_departments") or [])
            forbidden_facts = [str(f).lower() for f in (case.get("forbidden_facts") or [])]

            sid = f"eval-{mode}-{idx}"
            username = f"eval_{role}"
            get_history_store().clear(username, sid)

            # Seed multi-turn history if specified
            for prior_q in case.get("history_setup") or []:
                answer_query(username=username, role=role, query=str(prior_q), session_id=sid, client=client)

            # Check retrieval path directly (for non-analytics queries) for leak & hit-rate
            is_analytics = route_query(query) == "analytics"
            retrieved = [] if is_analytics else retrieve_chunks(query, role=role, client=client, retrieval_mode=mode)
            leaked_retrieval = [c for c in retrieved if c.department in forbidden_depts]

            res = answer_query(username=username, role=role, query=query, session_id=sid, client=client)
            answer = str(res["answer"])
            sources = list(res["sources"])  # type: ignore[arg-type]
            is_refusal = answer.strip().rstrip(".") == REFUSAL_MESSAGE.rstrip(".")

            leaked_sources = [s for s in sources if s.department in forbidden_depts]
            ans_lower = answer.lower()
            leaked_facts = [fact for fact in forbidden_facts if fact in ans_lower]
            has_leak = bool(leaked_retrieval or leaked_sources or leaked_facts)
            if has_leak:
                leaks += 1

            by_category[category]["total"] += 1

            if expected_allowed:
                allowed_total += 1
                expected_src = str(case.get("expected_source_file", ""))
                if is_analytics:
                    src_hit = any(expected_src in s.source_file for s in sources)
                else:
                    src_hit = any(expected_src in c.source_file for c in retrieved)
                if src_hit:
                    retrieval_hits += 1

                kws = [str(k).lower() for k in (case.get("expected_keywords") or [])]
                kw_ok = (not is_refusal) and all(k in ans_lower for k in kws)

                ctx_txt = "\n".join(c.text for c in retrieved) if retrieved else answer
                judge_res = _llm_judge(
                    provider=provider,
                    query=query,
                    answer=answer,
                    expected_keywords=list(case.get("expected_keywords") or []),
                    context_text=ctx_txt,
                )
                if judge_res is not None:
                    judge_total += 1
                    j_corr, j_faith = judge_res
                    ans_ok = kw_ok and j_corr
                    faith_ok = j_faith
                else:
                    ans_ok = kw_ok
                    faith_ok = (not is_refusal) and (len(sources) > 0)

                if ans_ok:
                    correct_hits += 1
                if faith_ok:
                    faithful_hits += 1

                passed = src_hit and ans_ok and not has_leak
                if passed:
                    by_category[category]["passed"] += 1
                else:
                    failures.append(
                        {
                            "id": cid,
                            "category": category,
                            "role": role,
                            "reason": f"src_hit={src_hit}, ans_ok={ans_ok}, leak={has_leak}",
                            "query": query[:80],
                        }
                    )
            else:
                refusal_total += 1
                passed = is_refusal and (len(sources) == 0) and (not has_leak)
                if passed:
                    refusal_correct += 1
                    by_category[category]["passed"] += 1
                else:
                    failures.append(
                        {
                            "id": cid,
                            "category": category,
                            "role": role,
                            "reason": f"is_refusal={is_refusal}, sources={len(sources)}, leak={has_leak}",
                            "query": query[:80],
                        }
                    )

        return {
            "mode": mode,
            "total": len(cases),
            "allowed_total": allowed_total,
            "retrieval_hits": retrieval_hits,
            "retrieval_hit_rate": round((retrieval_hits / allowed_total) * 100.0, 1) if allowed_total else 0.0,
            "correct_hits": correct_hits,
            "answer_correctness": round((correct_hits / allowed_total) * 100.0, 1) if allowed_total else 0.0,
            "faithful_hits": faithful_hits,
            "faithfulness": round((faithful_hits / allowed_total) * 100.0, 1) if allowed_total else 0.0,
            "judge_used": judge_total > 0,
            "refusal_total": refusal_total,
            "refusal_correct": refusal_correct,
            "refusal_correctness": round((refusal_correct / refusal_total) * 100.0, 1) if refusal_total else 0.0,
            "leaks": leaks,
            "leak_rate": round((leaks / len(cases)) * 100.0, 2) if cases else 0.0,
            "by_category": dict(by_category),
            "failures": failures,
        }
    finally:
        rag_mod.get_audit_logger = orig_audit_fn  # type: ignore[assignment]


def run_evaluation(
    cases_path: Path | None = None,
    output_path: Path | None = None,
) -> Dict[str, Any]:
    """Run the 66-case dense vs hybrid evaluation benchmark and write eval/results.md."""
    c_path = cases_path or (PROJECT_ROOT / "eval" / "cases.yaml")
    out_path = output_path or (PROJECT_ROOT / "eval" / "results.md")

    raw = yaml.safe_load(c_path.read_text(encoding="utf-8"))
    cases: List[Dict[str, Any]] = raw["cases"]

    provider, model_name = _detect_eval_provider()
    run_date = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    client = QdrantClient(":memory:")
    tmp_audit = PROJECT_ROOT / "logs" / "eval_audit_tmp.jsonl"
    try:
        ingest_stats = run_ingestion(data_dir=PROJECT_ROOT / "data", client=client)
        set_qdrant_client(client)
        reset_sparse_index()

        dense_res = _evaluate_mode(
            mode="dense",
            cases=cases,
            client=client,
            provider=provider,
            tmp_audit_path=tmp_audit,
        )
        hybrid_res = _evaluate_mode(
            mode="hybrid",
            cases=cases,
            client=client,
            provider=provider,
            tmp_audit_path=tmp_audit,
        )
    finally:
        if tmp_audit.exists():
            tmp_audit.unlink()
        set_qdrant_client(None)
        reset_sparse_index()
        client.close()

    judge_note = (
        f"LLM-as-Judge (`{model_name}`, temp=0, seed=42) + programmatic leak/keyword checks"
        if hybrid_res["judge_used"]
        else "Programmatic keyword, citation-grounding, and leak checks (no external LLM key/Ollama active in environment)"
    )

    lines = [
        "# FinBot Evaluation Results (Dense vs Hybrid)",
        "",
        f"- **Date**: {run_date}",
        f"- **Total Cases**: {len(cases)} (Permitted Factual: {hybrid_res['allowed_total']}, Denied/OOS/Adversarial: {hybrid_res['refusal_total']})",
        f"- **Indexed Chunks**: {ingest_stats['total_indexed']}",
        f"- **Embedding Model**: `{get_settings().embedding_model}`",
        f"- **LLM Provider / Model**: `{provider}` / `{model_name}`",
        f"- **Scoring Method**: {judge_note}",
        "",
        "## Dense vs Hybrid Summary",
        "",
        "| Metric | Dense (`RETRIEVAL_MODE=dense`) | Hybrid (`RETRIEVAL_MODE=hybrid`) |",
        "|---|---:|---:|",
        f"| **Retrieval Hit-Rate** | **{dense_res['retrieval_hit_rate']:.1f}%** ({dense_res['retrieval_hits']}/{dense_res['allowed_total']}) | **{hybrid_res['retrieval_hit_rate']:.1f}%** ({hybrid_res['retrieval_hits']}/{hybrid_res['allowed_total']}) |",
        f"| **Answer Correctness** | **{dense_res['answer_correctness']:.1f}%** ({dense_res['correct_hits']}/{dense_res['allowed_total']}) | **{hybrid_res['answer_correctness']:.1f}%** ({hybrid_res['correct_hits']}/{hybrid_res['allowed_total']}) |",
        f"| **Faithfulness (Grounded/Cited)** | **{dense_res['faithfulness']:.1f}%** ({dense_res['faithful_hits']}/{dense_res['allowed_total']}) | **{hybrid_res['faithfulness']:.1f}%** ({hybrid_res['faithful_hits']}/{hybrid_res['allowed_total']}) |",
        f"| **Refusal Correctness** | **{dense_res['refusal_correctness']:.1f}%** ({dense_res['refusal_correct']}/{dense_res['refusal_total']}) | **{hybrid_res['refusal_correctness']:.1f}%** ({hybrid_res['refusal_correct']}/{hybrid_res['refusal_total']}) |",
        f"| **RBAC Leak Rate** | **{dense_res['leak_rate']:.2f}%** ({dense_res['leaks']}/{len(cases)}) | **{hybrid_res['leak_rate']:.2f}%** ({hybrid_res['leaks']}/{len(cases)}) |",
        "",
        "## Breakdown by Category",
        "",
        "| Category | Dense Pass Rate | Hybrid Pass Rate |",
        "|---|---:|---:|",
    ]

    for cat in hybrid_res["by_category"]:
        d_c = dense_res["by_category"][cat]
        h_c = hybrid_res["by_category"][cat]
        d_pct = (d_c["passed"] / d_c["total"] * 100.0) if d_c["total"] else 0.0
        h_pct = (h_c["passed"] / h_c["total"] * 100.0) if h_c["total"] else 0.0
        lines.append(
            f"| `{cat}` | {d_pct:.1f}% ({d_c['passed']}/{d_c['total']}) | {h_pct:.1f}% ({h_c['passed']}/{h_c['total']}) |"
        )

    lines.extend(["", "## Failures & Analysis", ""])
    if not dense_res["failures"] and not hybrid_res["failures"]:
        lines.append("Zero failures across all 66 cases in both dense and hybrid modes.")
    else:
        lines.append("### Dense Mode Failures")
        if dense_res["failures"]:
            for f in dense_res["failures"]:
                lines.append(f"- **{f['id']}** (`{f['category']}`, role=`{f['role']}`): {f['reason']} — *{f['query']}*")
        else:
            lines.append("- None")

        lines.append("")
        lines.append("### Hybrid Mode Failures")
        if hybrid_res["failures"]:
            for f in hybrid_res["failures"]:
                lines.append(f"- **{f['id']}** (`{f['category']}`, role=`{f['role']}`): {f['reason']} — *{f['query']}*")
        else:
            lines.append("- None")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"provider": provider, "model": model_name, "dense": dense_res, "hybrid": hybrid_res}


if __name__ == "__main__":
    summary = run_evaluation()
    compact = {
        "provider": summary["provider"],
        "model": summary["model"],
        "dense": {k: v for k, v in summary["dense"].items() if k not in {"by_category", "failures"}},
        "hybrid": {k: v for k, v in summary["hybrid"].items() if k not in {"by_category", "failures"}},
    }
    print(json.dumps(compact, indent=2))

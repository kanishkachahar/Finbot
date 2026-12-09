"""CrossEncoder reranker for two-stage RBAC retrieval."""

from __future__ import annotations

import math
from dataclasses import replace
from functools import lru_cache
from typing import Any, List, Sequence

from app.config import get_settings
from app.schemas import RetrievedChunk


def _sigmoid(x: float) -> float:
    if x >= 30.0:
        return 1.0
    if x <= -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


@lru_cache(maxsize=2)
def get_reranker_model(model_name: str | None = None) -> Any:
    """Load and cache the CrossEncoder reranker model with offline cache fallback."""
    from sentence_transformers import CrossEncoder

    name = model_name or get_settings().reranker_model
    try:
        return CrossEncoder(name, local_files_only=True)
    except Exception:
        return CrossEncoder(name)


def rerank_chunks(
    query: str,
    chunks: Sequence[RetrievedChunk],
    top_k: int,
    *,
    allowed_departments: set[str] | None = None,
    role: str | None = None,
) -> List[RetrievedChunk]:
    """
    Re-score already RBAC-filtered candidate chunks using a CrossEncoder.

    Defense-in-depth: re-verifies allowed_departments / role if supplied so
    reranking can never admit or leak unauthorized chunks.
    """
    candidates: List[RetrievedChunk] = []
    for chunk in chunks:
        if allowed_departments is not None and chunk.department not in allowed_departments:
            continue
        if role is not None and chunk.allowed_roles and role not in chunk.allowed_roles:
            continue
        candidates.append(chunk)

    if not candidates:
        return []
    if len(candidates) == 1:
        return candidates[:top_k]

    model = get_reranker_model()
    pairs = [(query, c.text) for c in candidates]
    raw_scores = model.predict(pairs, show_progress_bar=False)

    scored: List[tuple[float, float, RetrievedChunk]] = []
    for chunk, raw_score in zip(candidates, raw_scores):
        prob = _sigmoid(float(raw_score))
        blended = round(0.25 * float(chunk.score) + 0.75 * prob, 4)
        updated = replace(chunk, score=blended)
        scored.append((prob, float(chunk.score), updated))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in scored[:top_k]]

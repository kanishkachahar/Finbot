"""Query router distinguishing structured CSV/numeric aggregations from RAG retrieval."""

from __future__ import annotations

import re
from typing import Literal

_ANALYTICS_INTENT_RE = re.compile(
    r"\b(average|avg|mean|sum|total|how\s+many|count|number\s+of|minimum|maximum|min|max|"
    r"by\s+department|per\s+department|by\s+location|per\s+location|by\s+quarter|per\s+quarter|by\s+role)\b",
    re.I,
)

# Guard against routing prose questions containing words like "total revenue target" from a single paragraph
# when not asking an aggregation/table question; keep single-person lookups in RAG.
_SINGLE_ENTITY_RE = re.compile(r"\bFINEMP\d+\b", re.I)


def route_query(query: str) -> Literal["analytics", "rag"]:
    """Route structured numeric/aggregation queries to the pandas analytics tool, else RAG."""
    if _SINGLE_ENTITY_RE.search(query):
        return "rag"
    if _ANALYTICS_INTENT_RE.search(query):
        return "analytics"
    return "rag"

"""RBAC-filtered BM25 sparse retrieval over ingested Qdrant chunk payloads."""

from __future__ import annotations

import math
import re
import threading
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from qdrant_client import QdrantClient

from app.config import get_settings
from app.rbac import get_allowed_departments

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_BM25_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "did", "do", "does",
        "for", "from", "had", "has", "have", "how", "i", "in", "is", "it", "its",
        "me", "my", "of", "on", "or", "our", "that", "the", "their", "them", "these",
        "they", "this", "those", "to", "was", "were", "what", "when", "where",
        "which", "who", "why", "with", "you", "your",
    }
)


def tokenize(text: str) -> List[str]:
    """Lowercase alphanumeric tokenizer (excluding stopwords) for BM25 indexing and queries."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _BM25_STOPWORDS and len(t) > 1]


@dataclass(frozen=True)
class SparseDoc:
    """Indexed document chunk with RBAC metadata for pre-filtered BM25 scoring."""

    point_id: str
    text: str
    department: str
    source_file: str
    section: str
    allowed_roles: Tuple[str, ...]
    tokens: Tuple[str, ...]
    tf: Counter[str]
    is_upload: bool = False


class SparseBM25Index:
    """In-memory BM25Okapi index enforcing RBAC filtering before scoring."""

    def __init__(self, docs: Sequence[SparseDoc], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs: List[SparseDoc] = list(docs)
        self.k1 = k1
        self.b = b
        self.num_docs = len(self.docs)
        self.avg_dl = (sum(len(d.tokens) for d in self.docs) / self.num_docs) if self.num_docs else 1.0

        df: Counter[str] = Counter()
        for d in self.docs:
            for term in d.tf.keys():
                df[term] += 1

        self.idf: Dict[str, float] = {
            term: math.log(1.0 + (self.num_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    @classmethod
    def from_qdrant(cls, client: QdrantClient, collection_name: str) -> "SparseBM25Index":
        """Build BM25 index from all payloads stored in the Qdrant collection."""
        existing = {c.name for c in client.get_collections().collections}
        if collection_name not in existing:
            return cls([])

        docs: List[SparseDoc] = []
        offset = None
        while True:
            points, next_offset = client.scroll(
                collection_name=collection_name,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for pt in points:
                payload = pt.payload or {}
                text = str(payload.get("text", ""))
                toks = tuple(tokenize(text))
                docs.append(
                    SparseDoc(
                        point_id=str(pt.id),
                        text=text,
                        department=str(payload.get("department", "unknown")),
                        source_file=str(payload.get("source_file", "unknown")),
                        section=str(payload.get("section", "Overview")),
                        allowed_roles=tuple(str(r) for r in (payload.get("allowed_roles") or ())),
                        tokens=toks,
                        tf=Counter(toks),
                        is_upload=bool(payload.get("is_upload", False)),
                    )
                )
            if next_offset is None:
                break
            offset = next_offset
        return cls(docs)

    def search(self, query: str, role: str, top_k: int = 25) -> List[Tuple[SparseDoc, float]]:
        """
        Score and return top_k chunks using BM25Okapi ONLY across chunks permitted to `role`.
        Unauthorized chunks are filtered out BEFORE scoring.
        """
        allowed_depts = set(get_allowed_departments(role))
        q_tokens = tokenize(query)
        if not q_tokens or not self.docs:
            return []

        scored: List[Tuple[SparseDoc, float]] = []
        for doc in self.docs:
            if doc.department not in allowed_depts or role not in doc.allowed_roles:
                continue

            dl = len(doc.tokens) or 1
            score = 0.0
            for term in q_tokens:
                tf_val = doc.tf.get(term, 0)
                if tf_val == 0:
                    continue
                idf_val = self.idf.get(term, 0.0)
                denom = tf_val + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                score += idf_val * (tf_val * (self.k1 + 1.0)) / denom

            if score > 0.0:
                scored.append((doc, score))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]


_index_lock = threading.Lock()
_cached_key: Tuple[int, str, int] | None = None
_cached_index: SparseBM25Index | None = None


def get_sparse_index(client: QdrantClient, collection_name: str | None = None) -> SparseBM25Index:
    """Return cached SparseBM25Index, rebuilding automatically if collection count changes."""
    global _cached_key, _cached_index
    col = collection_name or get_settings().qdrant_collection
    existing = {c.name for c in client.get_collections().collections}
    count = int(client.count(collection_name=col, exact=True).count) if col in existing else 0
    key = (id(client), col, count)
    with _index_lock:
        if _cached_index is None or _cached_key != key:
            _cached_index = SparseBM25Index.from_qdrant(client, col)
            _cached_key = key
        return _cached_index


def reset_sparse_index() -> None:
    """Clear cached sparse index (for tests)."""
    global _cached_key, _cached_index
    with _index_lock:
        _cached_key = None
        _cached_index = None

"""Idempotent document ingestion pipeline for Markdown and CSV files into Qdrant."""

from __future__ import annotations

import csv
import hashlib
import logging
import re
import uuid
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PayloadSchemaType,
    PointIdsList,
    PointStruct,
    VectorParams,
)
from sentence_transformers import SentenceTransformer

from app.config import get_settings
from app.rbac import get_allowed_roles_for_department

logger = logging.getLogger("finbot.ingest")

TARGET_MIN_TOKENS = 500
TARGET_MAX_TOKENS = 750
OVERLAP_TOKENS = 75
EMBEDDING_DIM = 384

_ATX_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_SETEXT_UNDERLINE_RE = re.compile(r"^\s*(=|-){3,}\s*$")
_WORD_OR_PUNCT_RE = re.compile(r"\S+")


@dataclass(frozen=True)
class ChunkRecord:
    """Single chunk ready for embedding and upsert into Qdrant."""

    point_id: str
    text: str
    department: str
    source_file: str
    section: str
    allowed_roles: List[str]
    chunk_index: int
    content_hash: str


def estimate_tokens(text: str) -> int:
    """Approximate token count (~1.3 tokens per whitespace-separated word)."""
    words = len(_WORD_OR_PUNCT_RE.findall(text))
    return max(1, int(round(words * 1.3))) if words else 0


def split_markdown_by_headings(text: str) -> List[Tuple[str, str]]:
    """
    Split a Markdown document into (section_breadcrumb, body_text) pairs.

    Supports both ATX headings (# / ## / ###) and Setext underline headings
    (Title followed by --- or ===), preserving hierarchical breadcrumbs.
    """
    lines = text.splitlines()
    sections: List[Tuple[str, str]] = []
    heading_stack: List[Tuple[int, str]] = []
    current_lines: List[str] = []
    current_section = "Overview"

    def flush_section() -> None:
        body = "\n".join(current_lines).strip()
        if body:
            sections.append((current_section, body))

    i = 0
    while i < len(lines):
        line = lines[i]
        atx_match = _ATX_HEADING_RE.match(line)
        if atx_match:
            flush_section()
            current_lines = []
            level = len(atx_match.group(1))
            title = atx_match.group(2).strip()
            heading_stack = [h for h in heading_stack if h[0] < level]
            heading_stack.append((level, title))
            current_section = " > ".join(h[1] for h in heading_stack)
            i += 1
            continue

        # Check Setext underline heading (e.g., "Executive Summary:\n-----------")
        if (
            i + 1 < len(lines)
            and line.strip()
            and not line.strip().startswith(("-", "*", "|", "#"))
            and _SETEXT_UNDERLINE_RE.match(lines[i + 1])
        ):
            flush_section()
            current_lines = []
            underline_char = lines[i + 1].strip()[0]
            level = 1 if underline_char == "=" else 2
            title = line.strip().rstrip(":")
            heading_stack = [h for h in heading_stack if h[0] < level]
            heading_stack.append((level, title))
            current_section = " > ".join(h[1] for h in heading_stack)
            i += 2
            continue

        current_lines.append(line)
        i += 1

    flush_section()
    return sections


def _split_long_block(text: str, max_tokens: int, overlap_tokens: int) -> List[str]:
    """Split an oversized text block into token-bounded overlapping segments."""
    if estimate_tokens(text) <= max_tokens:
        return [text.strip()]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    units: List[str] = []
    for para in paragraphs:
        if estimate_tokens(para) <= max_tokens:
            units.append(para)
        else:
            # Break long paragraph by lines or sentences
            sub_lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
            for ln in sub_lines:
                if estimate_tokens(ln) <= max_tokens:
                    units.append(ln)
                else:
                    words = ln.split()
                    step_words = max(50, int(max_tokens / 1.3))
                    overlap_words = max(10, int(overlap_tokens / 1.3))
                    idx = 0
                    while idx < len(words):
                        units.append(" ".join(words[idx : idx + step_words]))
                        if idx + step_words >= len(words):
                            break
                        idx += max(1, step_words - overlap_words)

    chunks: List[str] = []
    current: List[str] = []
    current_toks = 0

    for unit in units:
        u_toks = estimate_tokens(unit)
        if current and current_toks + u_toks > max_tokens:
            chunks.append("\n\n".join(current))
            # Keep trailing units up to overlap_tokens
            overlap_buf: List[str] = []
            overlap_tok_count = 0
            for prev_unit in reversed(current):
                p_toks = estimate_tokens(prev_unit)
                if overlap_tok_count + p_toks > overlap_tokens:
                    break
                overlap_buf.insert(0, prev_unit)
                overlap_tok_count += p_toks
            current = overlap_buf
            current_toks = overlap_tok_count

        current.append(unit)
        current_toks += u_toks

    if current:
        chunks.append("\n\n".join(current))
    return chunks


def chunk_markdown(
    text: str,
    source_file: str,
    max_tokens: int = TARGET_MAX_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
) -> List[Tuple[str, str]]:
    """
    Split Markdown by headings first, merging tiny adjacent subsections
    under TARGET_MIN_TOKENS only when they share the same top-level section,
    and splitting oversized sections by token limit with overlap.
    Returns list of (section, chunk_text).
    """
    raw_sections = split_markdown_by_headings(text)
    if not raw_sections:
        return []

    output: List[Tuple[str, str]] = []
    for section, body in raw_sections:
        # Prefix section breadcrumb to body so embeddings retain heading context
        prefixed = f"[{source_file} | {section}]\n{body}"
        for piece in _split_long_block(prefixed, max_tokens=max_tokens, overlap_tokens=overlap_tokens):
            output.append((section, piece))
    return output


def chunk_csv(
    path: Path,
    max_tokens: int = TARGET_MAX_TOKENS,
    overlap_rows: int = 2,
) -> List[Tuple[str, str]]:
    """
    Group CSV rows into token-bounded chunks, repeating the CSV header in every chunk.
    Returns list of (section_label, chunk_text).
    """
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        rows = list(reader)

    if not rows:
        return []

    header = rows[0]
    data_rows = rows[1:]
    if not data_rows:
        return [("Records", f"Columns: {', '.join(header)}")]

    header_line = "Columns: " + " | ".join(header)
    formatted_rows: List[str] = []
    for row in data_rows:
        pairs = [f"{col}={val}" for col, val in zip(header, row)]
        formatted_rows.append(" | ".join(pairs))

    chunks: List[Tuple[str, str]] = []
    start = 0
    total = len(formatted_rows)
    while start < total:
        buf: List[str] = [header_line]
        tok_count = estimate_tokens(header_line)
        end = start
        while end < total:
            row_str = formatted_rows[end]
            row_toks = estimate_tokens(row_str)
            if len(buf) > 1 and tok_count + row_toks > max_tokens:
                break
            buf.append(row_str)
            tok_count += row_toks
            end += 1

        section_label = f"Rows {start + 1}-{end} of {total}"
        chunks.append((section_label, "\n".join(buf)))
        if end >= total:
            break
        start = max(start + 1, end - overlap_rows)

    return chunks


def build_chunks_for_directory(data_dir: Path) -> List[ChunkRecord]:
    """Discover all department .md and .csv files and produce ChunkRecords."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    records: List[ChunkRecord] = []
    for dept_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        department = dept_dir.name
        allowed_roles = get_allowed_roles_for_department(department)

        for file_path in sorted(dept_dir.iterdir()):
            if not file_path.is_file():
                continue
            suffix = file_path.suffix.lower()
            if suffix in {".md", ".markdown"}:
                raw_text = file_path.read_text(encoding="utf-8")
                pieces = chunk_markdown(raw_text, source_file=file_path.name)
            elif suffix == ".csv":
                pieces = chunk_csv(file_path)
            else:
                continue

            for idx, (section, chunk_text) in enumerate(pieces):
                deterministic_key = f"{department}::{file_path.name}::{idx}"
                point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, deterministic_key))
                content_hash = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()[:16]
                records.append(
                    ChunkRecord(
                        point_id=point_id,
                        text=chunk_text,
                        department=department,
                        source_file=file_path.name,
                        section=section,
                        allowed_roles=allowed_roles,
                        chunk_index=idx,
                        content_hash=content_hash,
                    )
                )
    return records


@lru_cache(maxsize=1)
def get_embedding_model(model_name: str | None = None) -> SentenceTransformer:
    """Load and cache the SentenceTransformer embedding model (falls back to offline cache)."""
    settings = get_settings()
    name = model_name or settings.embedding_model
    try:
        return SentenceTransformer(name, local_files_only=True)
    except Exception:
        return SentenceTransformer(name)


def create_qdrant_client() -> QdrantClient:
    """Create a QdrantClient configured for either remote URL or local persistent path."""
    settings = get_settings()
    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url)
    qdrant_dir = settings.resolve_path(settings.qdrant_path)
    qdrant_dir.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(qdrant_dir))


def ensure_collection(client: QdrantClient, collection_name: str, vector_size: int = EMBEDDING_DIM) -> None:
    """Create the Qdrant collection and payload indexes if they do not already exist."""
    existing = {c.name for c in client.get_collections().collections}
    if collection_name not in existing:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        if settings_is_remote(client):
            for field_name, schema_type in (
                ("department", PayloadSchemaType.KEYWORD),
                ("allowed_roles", PayloadSchemaType.KEYWORD),
                ("source_file", PayloadSchemaType.KEYWORD),
            ):
                client.create_payload_index(
                    collection_name=collection_name,
                    field_name=field_name,
                    field_schema=schema_type,
                )


def settings_is_remote(client: QdrantClient) -> bool:
    """Return True when QdrantClient is connected to a remote server rather than local storage."""
    return getattr(client, "_client", None).__class__.__name__ == "QdrantRemote"


def _batched(items: List[ChunkRecord], size: int) -> Iterable[List[ChunkRecord]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def run_ingestion(
    data_dir: Path | None = None,
    client: QdrantClient | None = None,
    collection_name: str | None = None,
    batch_size: int = 32,
) -> Dict[str, int]:
    """
    Idempotently ingest all department files into Qdrant.

    Re-running updates changed/new chunks in place via deterministic UUID5 IDs
    and removes any stale chunks that no longer exist in the source files.
    """
    settings = get_settings()
    resolved_data = data_dir or settings.resolve_path(settings.data_dir)
    target_collection = collection_name or settings.qdrant_collection

    records = build_chunks_for_directory(resolved_data)
    model = get_embedding_model()
    vector_size = model.get_embedding_dimension() or EMBEDDING_DIM

    owns_client = client is None
    qclient = client or create_qdrant_client()
    try:
        ensure_collection(qclient, target_collection, vector_size=vector_size)

        # Prune stale point IDs (e.g. if a file shrank or was removed)
        current_ids = {r.point_id for r in records}
        existing_ids: set[str] = set()
        offset = None
        while True:
            points, next_offset = qclient.scroll(
                collection_name=target_collection,
                limit=256,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )
            for pt in points:
                existing_ids.add(str(pt.id))
            if next_offset is None:
                break
            offset = next_offset

        stale_ids = sorted(existing_ids - current_ids)
        if stale_ids:
            qclient.delete(
                collection_name=target_collection,
                points_selector=PointIdsList(points=list(stale_ids)),
            )

        for batch in _batched(records, batch_size):
            embeddings = model.encode(
                [r.text for r in batch],
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            point_structs = [
                PointStruct(
                    id=rec.point_id,
                    vector=emb.tolist(),
                    payload={
                        "text": rec.text,
                        "department": rec.department,
                        "source_file": rec.source_file,
                        "section": rec.section,
                        "allowed_roles": rec.allowed_roles,
                        "chunk_index": rec.chunk_index,
                        "content_hash": rec.content_hash,
                    },
                )
                for rec, emb in zip(batch, embeddings)
            ]
            qclient.upsert(collection_name=target_collection, points=point_structs)

        count_res = qclient.count(collection_name=target_collection, exact=True)
        return {
            "chunks_prepared": len(records),
            "stale_deleted": len(stale_ids),
            "total_indexed": int(count_res.count),
        }
    finally:
        if owns_client:
            qclient.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    summary = run_ingestion()
    logger.info("Ingestion summary: %s", summary)
    print(f"Ingestion complete: {summary}")

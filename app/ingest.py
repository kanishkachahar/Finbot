"""Idempotent document ingestion pipeline for Markdown and CSV files into Qdrant."""

from __future__ import annotations

import csv
import hashlib
import io
import logging
import re
import time
import unicodedata
import uuid
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pypdfium2 as pdfium
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PayloadSchemaType,
    PointIdsList,
    PointStruct,
    VectorParams,
)
from rapidocr_onnxruntime import RapidOCR
from sentence_transformers import SentenceTransformer

from app.config import get_settings
from app.rbac import build_qdrant_filter, get_allowed_roles_for_department
from app.security import DEPARTMENT_FILE_OWNERS
from app.sparse import reset_sparse_index

logger = logging.getLogger("finbot.ingest")

TARGET_MIN_TOKENS = 500
TARGET_MAX_TOKENS = 750
OVERLAP_TOKENS = 75
EMBEDDING_DIM = 384

_ATX_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_SETEXT_UNDERLINE_RE = re.compile(r"^\s*(=|-){3,}\s*$")
_WORD_OR_PUNCT_RE = re.compile(r"\S+")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
MAX_UPLOAD_FILENAME_LENGTH = 255
ALLOWED_UPLOAD_EXTENSIONS = {".md", ".markdown", ".txt", ".csv", ".pdf"}
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_OCR_PAGES = 20
_OCR_TEXT_FALLBACK_THRESHOLD = 300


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
    is_upload: bool = False
    uploaded_at: float = 0.0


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


def chunk_csv_text(
    text: str,
    max_tokens: int = TARGET_MAX_TOKENS,
    overlap_rows: int = 2,
) -> List[Tuple[str, str]]:
    """
    Group CSV text rows into token-bounded chunks, repeating the CSV header in every chunk.
    Returns list of (section_label, chunk_text).
    """
    rows = list(csv.reader(text.splitlines()))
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


def chunk_csv(
    path: Path,
    max_tokens: int = TARGET_MAX_TOKENS,
    overlap_rows: int = 2,
) -> List[Tuple[str, str]]:
    """
    Read a CSV file and group rows into token-bounded chunks with repeated headers.
    """
    return chunk_csv_text(
        path.read_text(encoding="utf-8"),
        max_tokens=max_tokens,
        overlap_rows=overlap_rows,
    )


@lru_cache(maxsize=1)
def _get_ocr_engine() -> RapidOCR:
    """Return cached RapidOCR engine for scanned/image-embedded PDF fallback."""
    return RapidOCR()


def _ocr_pdf_page(pdf_doc: pdfium.PdfDocument, page_index: int) -> str:
    """Render a PDF page to an image and extract text lines via RapidOCR."""
    page = pdf_doc[page_index]
    pil_img = page.render(scale=2.0).to_pil()
    result, _ = _get_ocr_engine()(np.asarray(pil_img))
    if not result:
        return ""
    lines = [str(item[1]).strip() for item in result if len(item) >= 2 and str(item[1]).strip()]
    return "\n".join(lines).strip()


def chunk_pdf_bytes(
    content: bytes,
    source_file: str,
    max_tokens: int = TARGET_MAX_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
) -> List[Tuple[str, str]]:
    """
    Extract text page-by-page from PDF bytes (falling back to OCR for scanned or
    image-embedded pages) and split into token-bounded overlapping chunks.
    """
    try:
        reader = PdfReader(io.BytesIO(content))
        if reader.is_encrypted:
            try:
                if reader.decrypt("") == 0:
                    raise ValueError("Encrypted PDF files are not supported.")
            except ValueError:
                raise
            except Exception as exc:
                raise ValueError("Encrypted PDF files are not supported.") from exc
    except ValueError:
        raise
    except (PdfReadError, Exception) as exc:
        raise ValueError("Invalid or unreadable PDF file.") from exc

    pdf_doc: Optional[pdfium.PdfDocument] = None
    ocr_pages_used = 0
    output: List[Tuple[str, str]] = []
    try:
        for page_num, page in enumerate(reader.pages, start=1):
            try:
                page_text = (page.extract_text() or "").strip()
            except Exception as exc:
                raise ValueError("Invalid or unreadable PDF file.") from exc

            try:
                has_images = bool(page.images)
            except Exception:
                has_images = False

            needs_ocr = (not page_text) or (has_images and len(page_text) < _OCR_TEXT_FALLBACK_THRESHOLD)
            if needs_ocr and ocr_pages_used < MAX_OCR_PAGES:
                try:
                    if pdf_doc is None:
                        pdf_doc = pdfium.PdfDocument(content)
                    ocr_text = _ocr_pdf_page(pdf_doc, page_num - 1)
                    ocr_pages_used += 1
                    if ocr_text and len(ocr_text) > len(page_text):
                        page_text = f"{ocr_text}\n\n{page_text}".strip() if page_text else ocr_text
                except Exception as exc:
                    logger.warning("PDF OCR fallback failed on %s page %d: %s", source_file, page_num, exc)

            if not page_text:
                continue
            section = f"Page {page_num}"
            prefixed = f"[{source_file} | {section}]\n{page_text}"
            for piece in _split_long_block(prefixed, max_tokens=max_tokens, overlap_tokens=overlap_tokens):
                output.append((section, piece))
    finally:
        if pdf_doc is not None:
            pdf_doc.close()

    if not output:
        raise ValueError("Uploaded PDF contains no extractable text.")
    return output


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


def _upsert_records(
    qclient: QdrantClient,
    collection_name: str,
    records: List[ChunkRecord],
    model: SentenceTransformer,
    batch_size: int = 32,
) -> None:
    """Embed and upsert ChunkRecords into Qdrant in batches."""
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
                    "is_upload": rec.is_upload,
                    "uploaded_at": rec.uploaded_at,
                },
            )
            for rec, emb in zip(batch, embeddings)
        ]
        qclient.upsert(collection_name=collection_name, points=point_structs)


def validate_upload_filename(raw_filename: str) -> str:
    """Validate and normalize an uploaded filename, rejecting path traversal and unsupported types."""
    cleaned = unicodedata.normalize("NFKC", raw_filename).strip()
    if not cleaned or "/" in cleaned or "\\" in cleaned or ".." in cleaned or cleaned.startswith("."):
        raise ValueError("Invalid filename.")
    if _CONTROL_CHAR_RE.search(cleaned):
        raise ValueError("Filename contains invalid control characters.")
    cleaned = re.sub(r"\s+", " ", cleaned)
    if len(cleaned) > MAX_UPLOAD_FILENAME_LENGTH:
        raise ValueError(f"Filename exceeds maximum length of {MAX_UPLOAD_FILENAME_LENGTH} characters.")
    suffix = Path(cleaned).suffix.lower()
    if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_UPLOAD_EXTENSIONS))
        raise ValueError(f"Unsupported file type '{suffix}'. Allowed types: {allowed}")
    if cleaned.lower() in {k.lower() for k in DEPARTMENT_FILE_OWNERS}:
        raise ValueError(f"Cannot overwrite protected dataset file '{cleaned}'. Please rename the file.")
    return cleaned


def ingest_file_content(
    *,
    filename: str,
    content: bytes,
    department: str,
    client: QdrantClient | None = None,
    collection_name: str | None = None,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """Validate, chunk, embed, and upsert an uploaded document into Qdrant with RBAC metadata."""
    safe_name = validate_upload_filename(filename)
    if not content:
        raise ValueError("Uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError(f"Uploaded file exceeds maximum allowed size ({MAX_UPLOAD_BYTES // (1024 * 1024)} MB).")

    suffix = Path(safe_name).suffix.lower()
    if suffix == ".pdf":
        pieces = chunk_pdf_bytes(content, source_file=safe_name)
    else:
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("Uploaded file must be valid UTF-8 text.") from exc

        if suffix == ".csv":
            pieces = chunk_csv_text(text)
        else:
            pieces = chunk_markdown(text, source_file=safe_name)

    if not pieces:
        raise ValueError("Uploaded file contains no indexable content.")

    allowed_roles = get_allowed_roles_for_department(department)
    uploaded_ts = time.time()
    records = [
        ChunkRecord(
            point_id=str(uuid.uuid5(uuid.NAMESPACE_DNS, f"upload::{department}::{safe_name}::{idx}")),
            text=chunk_text,
            department=department,
            source_file=safe_name,
            section=section,
            allowed_roles=allowed_roles,
            chunk_index=idx,
            content_hash=hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()[:16],
            is_upload=True,
            uploaded_at=uploaded_ts,
        )
        for idx, (section, chunk_text) in enumerate(pieces)
    ]

    settings = get_settings()
    target_collection = collection_name or settings.qdrant_collection
    model = get_embedding_model()
    vector_size = model.get_embedding_dimension() or EMBEDDING_DIM

    owns_client = client is None
    qclient = client or create_qdrant_client()
    try:
        ensure_collection(qclient, target_collection, vector_size=vector_size)
        # Remove prior chunks for this uploaded (department, source_file) before upserting
        qclient.delete(
            collection_name=target_collection,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[
                        FieldCondition(key="department", match=MatchValue(value=department)),
                        FieldCondition(key="source_file", match=MatchValue(value=safe_name)),
                        FieldCondition(key="is_upload", match=MatchValue(value=True)),
                    ]
                )
            ),
        )
        _upsert_records(qclient, target_collection, records, model, batch_size=batch_size)
        reset_sparse_index()
        count_res = qclient.count(collection_name=target_collection, exact=True)
        return {
            "filename": safe_name,
            "department": department,
            "chunks_indexed": len(records),
            "total_indexed": int(count_res.count),
        }
    finally:
        if owns_client:
            qclient.close()


def list_uploaded_documents(
    *,
    role: str,
    client: QdrantClient | None = None,
    collection_name: str | None = None,
) -> List[Dict[str, Any]]:
    """List user-uploaded documents visible to the given RBAC role."""
    settings = get_settings()
    target_collection = collection_name or settings.qdrant_collection
    owns_client = client is None
    qclient = client or create_qdrant_client()
    try:
        existing = {c.name for c in qclient.get_collections().collections}
        if target_collection not in existing:
            return []

        base_filter = build_qdrant_filter(role)
        upload_filter = Filter(
            must=[
                *(base_filter.must or []),
                FieldCondition(key="is_upload", match=MatchValue(value=True)),
            ]
        )
        counts: Dict[Tuple[str, str], int] = {}
        offset = None
        while True:
            points, next_offset = qclient.scroll(
                collection_name=target_collection,
                scroll_filter=upload_filter,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for pt in points:
                payload = pt.payload or {}
                key = (str(payload.get("department", "")), str(payload.get("source_file", "")))
                counts[key] = counts.get(key, 0) + 1
            if next_offset is None:
                break
            offset = next_offset

        return [
            {"department": dept, "filename": fname, "chunks": cnt}
            for (dept, fname), cnt in sorted(counts.items())
        ]
    finally:
        if owns_client:
            qclient.close()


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

        _upsert_records(qclient, target_collection, records, model, batch_size=batch_size)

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

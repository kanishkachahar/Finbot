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
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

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
from app.security import _ZERO_WIDTH_RE, DEPARTMENT_FILE_OWNERS, inspect_prompt_injection
from app.sparse import reset_sparse_index

logger = logging.getLogger("finbot.ingest")

DEFAULT_OVERLAP_TOKENS = 32
OVERLAP_TOKENS = DEFAULT_OVERLAP_TOKENS
EMBEDDING_DIM = 384

_ATX_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_SETEXT_UNDERLINE_RE = re.compile(r"^\s*(=|-){3,}\s*$")
_WORD_OR_PUNCT_RE = re.compile(r"\S+")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
MAX_UPLOAD_FILENAME_LENGTH = 255
ALLOWED_UPLOAD_EXTENSIONS = {".md", ".markdown", ".txt", ".csv", ".pdf"}
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_PDF_PAGES = 100
MAX_OCR_PAGES = 20
MAX_OCR_RENDER_DIM = 2048
MAX_UPLOAD_CHUNKS = 500
_OCR_TEXT_FALLBACK_THRESHOLD = 300


class UploadOwnershipError(PermissionError):
    """Raised when a user attempts to overwrite another user's uploaded file."""


class UploadInjectionError(ValueError):
    """Raised when an uploaded document contains prompt-injection content."""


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
    uploaded_by: str = ""


def get_model_max_seq_length(model: SentenceTransformer | None = None) -> int:
    """Return the embedding model's maximum sequence length (in model tokens)."""
    active_model = model or get_embedding_model()
    return int(getattr(active_model, "max_seq_length", 256) or 256)


def count_model_tokens(
    text: str,
    *,
    model: SentenceTransformer | None = None,
    include_special_tokens: bool = True,
) -> int:
    """Count exact tokens using the active embedding model's own tokenizer."""
    if not text:
        return 0
    active_model = model or get_embedding_model()
    return len(active_model.tokenizer.encode(text, add_special_tokens=include_special_tokens))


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


def _fit_prefix_words(
    words: List[str],
    start_idx: int,
    header: str,
    max_tokens: int,
    tok_len: Any,
) -> int:
    """Find the largest end index (> start_idx) whose joined words + header fit in max_tokens."""
    def assemble(span: str) -> str:
        return f"{header}\n{span}".strip() if header else span.strip()

    lo = start_idx + 1
    hi = len(words)
    best = start_idx
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = assemble(" ".join(words[start_idx:mid]))
        if tok_len(candidate) <= max_tokens:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _split_oversized_unit(
    unit: str,
    header: str,
    max_tokens: int,
    tok_len: Any,
    *,
    max_chunks: int | None = None,
) -> List[str]:
    """Split an oversized unit by sentences, words, or characters so each piece + header <= max_tokens."""
    def assemble(span: str) -> str:
        return f"{header}\n{span}".strip() if header else span.strip()

    # Fast character guard: skip expensive full-string tokenization on huge blocks before splitting
    if len(unit) <= max_tokens * 16 and tok_len(assemble(unit)) <= max_tokens:
        return [unit]

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", unit) if s.strip()]
    if len(sentences) > 1:
        pieces: List[str] = []
        for sent in sentences:
            if len(sent) <= max_tokens * 16 and tok_len(assemble(sent)) <= max_tokens:
                pieces.append(sent)
            else:
                remaining_budget = (max_chunks - len(pieces)) if max_chunks is not None else None
                pieces.extend(
                    _split_oversized_unit(
                        sent,
                        header,
                        max_tokens,
                        tok_len,
                        max_chunks=remaining_budget,
                    )
                )
            if max_chunks is not None and len(pieces) > max_chunks:
                return pieces[: max_chunks + 1]
        return pieces

    words = unit.split()
    pieces = []
    idx = 0
    while idx < len(words):
        if max_chunks is not None and len(pieces) > max_chunks:
            return pieces[: max_chunks + 1]
        end = _fit_prefix_words(words, idx, header, max_tokens, tok_len)
        if end > idx:
            pieces.append(" ".join(words[idx:end]))
            idx = end
            continue

        # Single token/word exceeds max_tokens even alone: slice by characters via binary search
        word = words[idx]
        c_idx = 0
        while c_idx < len(word):
            if max_chunks is not None and len(pieces) > max_chunks:
                return pieces[: max_chunks + 1]
            lo, hi = c_idx + 1, len(word)
            c_best = c_idx
            while lo <= hi:
                mid = (lo + hi) // 2
                if tok_len(assemble(word[c_idx:mid])) <= max_tokens:
                    c_best = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
            if c_best == c_idx:
                c_best = c_idx + 1
            pieces.append(word[c_idx:c_best])
            c_idx = c_best
        idx += 1

    return pieces


def _split_long_block(
    text: str,
    max_tokens: int,
    overlap_tokens: int,
    *,
    header: str = "",
    model: SentenceTransformer | None = None,
    max_chunks: int | None = None,
) -> List[str]:
    """
    Split a text block into chunks measured by the embedding model's tokenizer
    so every emitted chunk (including its header and special tokens) fits within max_tokens.
    Stops early if `max_chunks` is exceeded.
    """
    active_model = model or get_embedding_model()
    tokenizer = active_model.tokenizer
    model_limit = get_model_max_seq_length(active_model)
    effective_max = min(max_tokens, model_limit)

    def tok_len(s: str) -> int:
        return len(tokenizer.encode(s, add_special_tokens=True))

    active_header = header.strip()
    # Guard against pathologically long headers starving all body tokens
    if active_header and tok_len(f"{active_header}\nx") > effective_max:
        budget = max(16, effective_max // 4)
        while active_header and tok_len(f"{active_header}\nx") > effective_max and len(active_header) > budget:
            active_header = active_header[: max(0, len(active_header) - 16)].rstrip()

    def assemble(body_text: str) -> str:
        cleaned = body_text.strip()
        if not active_header:
            return cleaned
        return f"{active_header}\n{cleaned}" if cleaned else active_header

    if len(text) <= effective_max * 16 and tok_len(assemble(text)) <= effective_max:
        return [assemble(text)]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    units: List[str] = []
    for para in paragraphs:
        if len(para) <= effective_max * 16 and tok_len(assemble(para)) <= effective_max:
            units.append(para)
        else:
            sub_lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
            for ln in sub_lines:
                if len(ln) <= effective_max * 16 and tok_len(assemble(ln)) <= effective_max:
                    units.append(ln)
                else:
                    remaining_budget = (max_chunks - len(units)) if max_chunks is not None else None
                    units.extend(
                        _split_oversized_unit(
                            ln,
                            active_header,
                            effective_max,
                            tok_len,
                            max_chunks=remaining_budget,
                        )
                    )
                if max_chunks is not None and len(units) > max_chunks * 3:
                    break
        if max_chunks is not None and len(units) > max_chunks * 3:
            break

    header_toks = tok_len(active_header) if active_header else int(tokenizer.num_special_tokens_to_add(pair=False))
    effective_overlap = min(max(0, overlap_tokens), max(0, (effective_max - header_toks) // 3))

    chunks: List[str] = []
    current: List[str] = []

    for unit in units:
        candidate = "\n\n".join([*current, unit]) if current else unit
        if current and tok_len(assemble(candidate)) > effective_max:
            chunks.append(assemble("\n\n".join(current)))
            if max_chunks is not None and len(chunks) > max_chunks:
                return chunks

            overlap_buf: List[str] = []
            for prev_unit in reversed(current):
                trial_overlap = [prev_unit, *overlap_buf]
                trial_with_next = [*trial_overlap, unit]
                if (
                    tok_len("\n\n".join(trial_overlap)) > effective_overlap
                    or tok_len(assemble("\n\n".join(trial_with_next))) > effective_max
                ):
                    break
                overlap_buf = trial_overlap
            current = overlap_buf

        current.append(unit)

    if current:
        chunks.append(assemble("\n\n".join(current)))
    return chunks


def chunk_markdown(
    text: str,
    source_file: str,
    max_tokens: int | None = None,
    overlap_tokens: int = OVERLAP_TOKENS,
    model: SentenceTransformer | None = None,
    max_chunks: int | None = None,
) -> List[Tuple[str, str]]:
    """
    Split Markdown by headings first and then split oversized sections using
    the embedding model's tokenizer so no chunk (including header) is truncated.
    Returns list of (section, chunk_text).
    """
    raw_sections = split_markdown_by_headings(text)
    if not raw_sections:
        return []

    active_model = model or get_embedding_model()
    effective_max = get_model_max_seq_length(active_model)
    if max_tokens is not None:
        effective_max = min(max_tokens, effective_max)

    output: List[Tuple[str, str]] = []
    for section, body in raw_sections:
        header = f"[{source_file} | {section}]"
        remaining_budget = (max_chunks - len(output)) if max_chunks is not None else None
        for piece in _split_long_block(
            body,
            max_tokens=effective_max,
            overlap_tokens=overlap_tokens,
            header=header,
            model=active_model,
            max_chunks=remaining_budget,
        ):
            output.append((section, piece))
            if max_chunks is not None and len(output) > max_chunks:
                raise ValueError(
                    f"Uploaded file produces more than {max_chunks} chunks, exceeding maximum allowed ({max_chunks})."
                )
    return output


def chunk_csv_text(
    text: str,
    max_tokens: int | None = None,
    overlap_rows: int = 2,
    model: SentenceTransformer | None = None,
    max_chunks: int | None = None,
) -> List[Tuple[str, str]]:
    """
    Group CSV text rows into chunks bounded by the embedding model's tokenizer
    (including the repeated CSV header) so no chunk is truncated.
    Returns list of (section_label, chunk_text).
    """
    rows = list(csv.reader(text.splitlines()))
    if not rows:
        return []

    header = rows[0]
    data_rows = rows[1:]
    if not data_rows:
        return [("Records", f"Columns: {', '.join(header)}")]

    active_model = model or get_embedding_model()
    tokenizer = active_model.tokenizer
    effective_max = get_model_max_seq_length(active_model)
    if max_tokens is not None:
        effective_max = min(max_tokens, effective_max)

    def tok_len(s: str) -> int:
        return len(tokenizer.encode(s, add_special_tokens=True))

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
        end = start
        while end < total:
            row_str = formatted_rows[end]
            candidate = "\n".join([*buf, row_str])
            if tok_len(candidate) > effective_max:
                if len(buf) > 1:
                    break
                # Single row + header exceeds effective_max: split that row cleanly with header
                for piece in _split_long_block(
                    row_str,
                    max_tokens=effective_max,
                    overlap_tokens=0,
                    header=header_line,
                    model=active_model,
                ):
                    chunks.append((f"Rows {end + 1}-{end + 1} of {total}", piece))
                    if max_chunks is not None and len(chunks) > max_chunks:
                        raise ValueError(
                            f"Uploaded file produces more than {max_chunks} chunks, exceeding maximum allowed ({max_chunks})."
                        )
                end += 1
                buf = []
                break
            buf.append(row_str)
            end += 1

        if buf and len(buf) > 1:
            section_label = f"Rows {start + 1}-{end} of {total}"
            chunks.append((section_label, "\n".join(buf)))
            if max_chunks is not None and len(chunks) > max_chunks:
                raise ValueError(
                    f"Uploaded file produces more than {max_chunks} chunks, exceeding maximum allowed ({max_chunks})."
                )
        if end >= total:
            break
        start = max(start + 1, end - overlap_rows)

    return chunks


def chunk_csv(
    path: Path,
    max_tokens: int | None = None,
    overlap_rows: int = 2,
    model: SentenceTransformer | None = None,
) -> List[Tuple[str, str]]:
    """
    Read a CSV file and group rows into tokenizer-bounded chunks with repeated headers.
    """
    return chunk_csv_text(
        path.read_text(encoding="utf-8"),
        max_tokens=max_tokens,
        overlap_rows=overlap_rows,
        model=model,
    )


@lru_cache(maxsize=1)
def _get_ocr_engine() -> RapidOCR:
    """Return cached RapidOCR engine for scanned/image-embedded PDF fallback."""
    return RapidOCR()


def _ocr_pdf_page(pdf_doc: pdfium.PdfDocument, page_index: int) -> str:
    """Render a PDF page to an image (clamped to MAX_OCR_RENDER_DIM) and extract text via RapidOCR."""
    page = pdf_doc[page_index]
    try:
        page_w, page_h = page.get_size()
        max_dim = max(float(page_w), float(page_h), 1.0)
        render_scale = max(0.25, min(2.0, float(MAX_OCR_RENDER_DIM) / max_dim))
    except Exception:
        render_scale = 2.0
    pil_img = page.render(scale=render_scale).to_pil()
    if max(pil_img.size) > MAX_OCR_RENDER_DIM:
        pil_img.thumbnail((MAX_OCR_RENDER_DIM, MAX_OCR_RENDER_DIM))
    result, _ = _get_ocr_engine()(np.asarray(pil_img))
    if not result:
        return ""
    lines = [str(item[1]).strip() for item in result if len(item) >= 2 and str(item[1]).strip()]
    return "\n".join(lines).strip()


def _extract_pdf_chunks_with_ocr_texts(
    content: bytes,
    source_file: str,
    max_tokens: int | None = None,
    overlap_tokens: int = OVERLAP_TOKENS,
    model: SentenceTransformer | None = None,
    max_chunks: int | None = None,
) -> Tuple[List[Tuple[str, str]], List[str]]:
    """
    Extract PDF chunks and also return OCR-derived page texts for OCR-aware scanning.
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

    if len(reader.pages) > MAX_PDF_PAGES:
        raise ValueError(f"Uploaded PDF exceeds maximum allowed page count ({MAX_PDF_PAGES} pages).")

    active_model = model or get_embedding_model()
    effective_max = get_model_max_seq_length(active_model)
    if max_tokens is not None:
        effective_max = min(max_tokens, effective_max)

    pdf_doc: Optional[pdfium.PdfDocument] = None
    ocr_pages_used = 0
    output: List[Tuple[str, str]] = []
    ocr_texts: List[str] = []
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
            used_ocr_here = False
            if needs_ocr and ocr_pages_used < MAX_OCR_PAGES:
                try:
                    if pdf_doc is None:
                        pdf_doc = pdfium.PdfDocument(content)
                    ocr_text = _ocr_pdf_page(pdf_doc, page_num - 1)
                    ocr_pages_used += 1
                    if ocr_text:
                        ocr_texts.append(ocr_text)
                        used_ocr_here = True
                    if ocr_text and len(ocr_text) > len(page_text):
                        page_text = f"{ocr_text}\n\n{page_text}".strip() if page_text else ocr_text
                except Exception as exc:
                    logger.warning("PDF OCR fallback failed on %s page %d: %s", source_file, page_num, exc)

            if not page_text:
                continue
            if used_ocr_here:
                ocr_texts.append(page_text)
            section = f"Page {page_num}"
            header = f"[{source_file} | {section}]"
            remaining_budget = (max_chunks - len(output)) if max_chunks is not None else None
            for piece in _split_long_block(
                page_text,
                max_tokens=effective_max,
                overlap_tokens=overlap_tokens,
                header=header,
                model=active_model,
                max_chunks=remaining_budget,
            ):
                output.append((section, piece))
                if max_chunks is not None and len(output) > max_chunks:
                    raise ValueError(
                        f"Uploaded file produces more than {max_chunks} chunks, exceeding maximum allowed ({max_chunks})."
                    )
    finally:
        if pdf_doc is not None:
            pdf_doc.close()

    if not output:
        raise ValueError("Uploaded PDF contains no extractable text.")
    return output, ocr_texts


def chunk_pdf_bytes(
    content: bytes,
    source_file: str,
    max_tokens: int | None = None,
    overlap_tokens: int = OVERLAP_TOKENS,
    model: SentenceTransformer | None = None,
) -> List[Tuple[str, str]]:
    """
    Extract text page-by-page from PDF bytes (falling back to OCR for scanned or
    image-embedded pages) and split into token-bounded overlapping chunks.
    """
    pieces, _ = _extract_pdf_chunks_with_ocr_texts(
        content=content,
        source_file=source_file,
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
        model=model,
    )
    return pieces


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
                    "uploaded_by": rec.uploaded_by,
                },
            )
            for rec, emb in zip(batch, embeddings)
        ]
        qclient.upsert(collection_name=collection_name, points=point_structs)


def validate_upload_filename(raw_filename: str) -> str:
    """Validate and normalize an uploaded filename, rejecting path traversal and unsupported types."""
    cleaned = unicodedata.normalize("NFKC", raw_filename)
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned).strip()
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


def _scan_upload_for_injection(
    pieces: List[Tuple[str, str]],
    raw_text: str = "",
    ocr_texts: Sequence[str] | None = None,
) -> None:
    """Reject uploaded documents containing prompt-injection payloads."""
    combined_chunks = "\n\n".join(chunk_text for _, chunk_text in pieces)
    candidates = [raw_text, combined_chunks, *(chunk_text for _, chunk_text in pieces)]
    for candidate in candidates:
        if not candidate:
            continue
        check = inspect_prompt_injection(candidate, ocr_mode=False)
        if check.blocked:
            raise UploadInjectionError(
                "Uploaded file rejected: potential prompt-injection content detected."
            )

    if ocr_texts:
        ocr_list = [t for t in ocr_texts if t]
        for ocr_candidate in ["\n\n".join(ocr_list), *ocr_list]:
            if not ocr_candidate:
                continue
            if inspect_prompt_injection(ocr_candidate, ocr_mode=True).blocked:
                raise UploadInjectionError(
                    "Uploaded file rejected: potential prompt-injection content detected."
                )


def ingest_file_content(
    *,
    filename: str,
    content: bytes,
    department: str,
    uploaded_by: str = "",
    client: QdrantClient | None = None,
    collection_name: str | None = None,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """Validate, scan, chunk, embed, and upsert an uploaded document into Qdrant with RBAC metadata."""
    safe_name = validate_upload_filename(filename)
    uploader = uploaded_by.strip()
    if not content:
        raise ValueError("Uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError(f"Uploaded file exceeds maximum allowed size ({MAX_UPLOAD_BYTES // (1024 * 1024)} MB).")

    raw_text = ""
    ocr_texts: List[str] = []
    suffix = Path(safe_name).suffix.lower()
    if suffix == ".pdf":
        pieces, ocr_texts = _extract_pdf_chunks_with_ocr_texts(
            content,
            source_file=safe_name,
            max_chunks=MAX_UPLOAD_CHUNKS,
        )
    else:
        try:
            raw_text = content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("Uploaded file must be valid UTF-8 text.") from exc

        # Pre-tokenization bound check: fail fast before running the HuggingFace tokenizer on huge payloads
        model_max_seq = get_model_max_seq_length()
        estimated_min_tokens = max(len(raw_text.split()), len(raw_text) // 32)
        if estimated_min_tokens > MAX_UPLOAD_CHUNKS * model_max_seq:
            raise ValueError(
                f"Uploaded file estimated size exceeds maximum allowed chunks ({MAX_UPLOAD_CHUNKS})."
            )

        if suffix == ".csv":
            pieces = chunk_csv_text(raw_text, max_chunks=MAX_UPLOAD_CHUNKS)
        else:
            pieces = chunk_markdown(raw_text, source_file=safe_name, max_chunks=MAX_UPLOAD_CHUNKS)

    if not pieces:
        raise ValueError("Uploaded file contains no indexable content.")
    if len(pieces) > MAX_UPLOAD_CHUNKS:
        raise ValueError(
            f"Uploaded file produces {len(pieces)} chunks, exceeding maximum allowed ({MAX_UPLOAD_CHUNKS})."
        )

    _scan_upload_for_injection(pieces, raw_text=raw_text, ocr_texts=ocr_texts)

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
            uploaded_by=uploader,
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
        upload_match_filter = Filter(
            must=[
                FieldCondition(key="department", match=MatchValue(value=department)),
                FieldCondition(key="source_file", match=MatchValue(value=safe_name)),
                FieldCondition(key="is_upload", match=MatchValue(value=True)),
            ]
        )
        existing_points, _ = qclient.scroll(
            collection_name=target_collection,
            scroll_filter=upload_match_filter,
            limit=16,
            with_payload=True,
            with_vectors=False,
        )
        if existing_points:
            existing_owners = {
                str((pt.payload or {}).get("uploaded_by", "")).strip().lower()
                for pt in existing_points
            }
            if not uploader or any(owner != uploader.lower() for owner in existing_owners):
                raise UploadOwnershipError(
                    f"Cannot overwrite '{safe_name}': file is owned by another user."
                )

        # Remove prior chunks for this owner's uploaded (department, source_file) before upserting
        qclient.delete(
            collection_name=target_collection,
            points_selector=FilterSelector(filter=upload_match_filter),
        )
        _upsert_records(qclient, target_collection, records, model, batch_size=batch_size)
        reset_sparse_index()
        count_res = qclient.count(collection_name=target_collection, exact=True)
        return {
            "filename": safe_name,
            "department": department,
            "chunks_indexed": len(records),
            "total_indexed": int(count_res.count),
            "uploaded_by": uploader,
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
        owners: Dict[Tuple[str, str], str] = {}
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
                if key not in owners:
                    owners[key] = str(payload.get("uploaded_by", ""))
            if next_offset is None:
                break
            offset = next_offset

        return [
            {
                "department": dept,
                "filename": fname,
                "chunks": cnt,
                "uploaded_by": owners.get((dept, fname), ""),
            }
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
    max_seq_len = get_model_max_seq_length(model)
    print(f"Embedding model '{settings.embedding_model}' max_seq_length={max_seq_len}")
    logger.info("Embedding model '%s' max_seq_length=%d", settings.embedding_model, max_seq_len)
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

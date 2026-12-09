"""Tests for RBAC-enforced document upload, validation, and retrieval."""

from __future__ import annotations

import io
from typing import Generator

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchValue

from app.config import get_settings
from app.ingest import MAX_UPLOAD_BYTES
from app.rag import REFUSAL_MESSAGE
from app.sparse import reset_sparse_index
from tests.conftest import login_token


@pytest.fixture(autouse=True)
def _cleanup_uploaded_points(test_qdrant_client: QdrantClient) -> Generator[None, None, None]:
    """Remove any uploaded chunks after each test to keep the shared session Qdrant clean."""
    yield
    test_qdrant_client.delete(
        collection_name=get_settings().qdrant_collection,
        points_selector=FilterSelector(
            filter=Filter(must=[FieldCondition(key="is_upload", match=MatchValue(value=True))])
        ),
    )
    reset_sparse_index()


def test_upload_requires_authentication(api_client: TestClient) -> None:
    resp = api_client.post(
        "/documents/upload",
        files={"file": ("notes.md", b"# Notes\nHello", "text/markdown")},
    )
    assert resp.status_code == 401


def test_upload_markdown_and_csv_searchable_with_rbac_isolation(api_client: TestClient) -> None:
    tony_tok = login_token(api_client, "Tony", "password123")
    sam_tok = login_token(api_client, "Sam", "financepass")
    admin_tok = login_token(api_client, "Admin", "adminpass123")

    md_bytes = (
        b"# Project Helios\n\n"
        b"Project Helios launches on October 19, 2026 using the Orion gateway.\n"
    )
    up_resp = api_client.post(
        "/documents/upload",
        headers={"Authorization": f"Bearer {tony_tok}"},
        files={"file": ("project_helios.md", md_bytes, "text/markdown")},
        data={"department": "engineering"},
    )
    assert up_resp.status_code == 200
    body = up_resp.json()
    assert body["filename"] == "project_helios.md"
    assert body["department"] == "engineering"
    assert body["chunks_indexed"] >= 1

    # Engineering user sees it in uploads list and can query it
    list_tony = api_client.get("/documents/uploads", headers={"Authorization": f"Bearer {tony_tok}"})
    assert list_tony.status_code == 200
    assert any(d["filename"] == "project_helios.md" for d in list_tony.json())

    chat_tony = api_client.post(
        "/chat",
        headers={"Authorization": f"Bearer {tony_tok}"},
        json={"message": "When does Project Helios launch and what gateway does it use?"},
    )
    assert chat_tony.status_code == 200
    assert "October 19, 2026" in chat_tony.json()["answer"]
    assert any(s["source_file"] == "project_helios.md" for s in chat_tony.json()["sources"])

    # Finance user CANNOT see it in uploads list and CANNOT retrieve it via chat
    list_sam = api_client.get("/documents/uploads", headers={"Authorization": f"Bearer {sam_tok}"})
    assert list_sam.status_code == 200
    assert all(d["filename"] != "project_helios.md" for d in list_sam.json())

    chat_sam = api_client.post(
        "/chat",
        headers={"Authorization": f"Bearer {sam_tok}"},
        json={"message": "When does Project Helios launch and what gateway does it use?"},
    )
    assert chat_sam.status_code == 200
    assert chat_sam.json()["answer"] == REFUSAL_MESSAGE
    assert chat_sam.json()["sources"] == []

    # C-level Admin CAN see and query it
    chat_admin = api_client.post(
        "/chat",
        headers={"Authorization": f"Bearer {admin_tok}"},
        json={"message": "When does Project Helios launch?"},
    )
    assert chat_admin.status_code == 200
    assert "October 19, 2026" in chat_admin.json()["answer"]

    # CSV upload into general collection works for all roles
    csv_bytes = b"metric,value\nhelios_uptime_target,99.99%\n"
    up_csv = api_client.post(
        "/documents/upload",
        headers={"Authorization": f"Bearer {tony_tok}"},
        files={"file": ("sla_targets.csv", csv_bytes, "text/csv")},
        data={"department": "general"},
    )
    assert up_csv.status_code == 200
    chat_sam_csv = api_client.post(
        "/chat",
        headers={"Authorization": f"Bearer {sam_tok}"},
        json={"message": "What is the helios_uptime_target in sla_targets.csv?"},
    )
    assert chat_sam_csv.status_code == 200
    assert "99.99%" in chat_sam_csv.json()["answer"]


def test_upload_forbids_unauthorized_department(api_client: TestClient) -> None:
    tony_tok = login_token(api_client, "Tony", "password123")
    resp = api_client.post(
        "/documents/upload",
        headers={"Authorization": f"Bearer {tony_tok}"},
        files={"file": ("secret.md", b"# Secret\nData", "text/markdown")},
        data={"department": "hr"},
    )
    assert resp.status_code == 403


def test_upload_validation_and_reupload_replacement(api_client: TestClient) -> None:
    tony_tok = login_token(api_client, "Tony", "password123")
    headers = {"Authorization": f"Bearer {tony_tok}"}

    # Path traversal rejected
    bad_path = api_client.post(
        "/documents/upload",
        headers=headers,
        files={"file": ("../evil.md", b"# Bad", "text/markdown")},
    )
    assert bad_path.status_code == 400

    # Unsupported extension rejected
    bad_ext = api_client.post(
        "/documents/upload",
        headers=headers,
        files={"file": ("payload.exe", b"MZ", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    # Protected dataset filename rejected
    bad_core = api_client.post(
        "/documents/upload",
        headers=headers,
        files={"file": ("hr_data.csv", b"a,b\n1,2\n", "text/csv")},
        data={"department": "general"},
    )
    assert bad_core.status_code == 400

    # Empty file rejected
    empty = api_client.post(
        "/documents/upload",
        headers=headers,
        files={"file": ("empty.txt", b"", "text/plain")},
    )
    assert empty.status_code == 400

    # Non-UTF-8 binary rejected
    binary = api_client.post(
        "/documents/upload",
        headers=headers,
        files={"file": ("bad.txt", b"\xff\xfe\x00\x80", "text/plain")},
    )
    assert binary.status_code == 400

    # Oversized file rejected
    too_big = api_client.post(
        "/documents/upload",
        headers=headers,
        files={"file": ("big.txt", b"a" * (MAX_UPLOAD_BYTES + 1), "text/plain")},
    )
    assert too_big.status_code == 413

    # Re-uploading same filename replaces prior content
    r1 = api_client.post(
        "/documents/upload",
        headers=headers,
        files={"file": ("release_note.txt", b"Codename is Bluebird.\n", "text/plain")},
    )
    assert r1.status_code == 200

    r2 = api_client.post(
        "/documents/upload",
        headers=headers,
        files={"file": ("release_note.txt", b"Codename is Falcon.\n", "text/plain")},
    )
    assert r2.status_code == 200

    q_res = api_client.post(
        "/chat",
        headers=headers,
        json={"message": "What is the codename in release_note.txt?"},
    )
    assert q_res.status_code == 200
    assert "Falcon" in q_res.json()["answer"]
    assert "Bluebird" not in q_res.json()["answer"]


def _make_minimal_pdf(text: str) -> bytes:
    """Create a valid single-page PDF containing extractable Helvetica text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1") if text else b""
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        b"4 0 obj << /Length " + str(len(stream)).encode() + b" >> stream\n" + stream + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode())
    out.extend(f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode())
    return bytes(out)


def test_upload_pdf_extracts_text_enforces_rbac_and_rejects_bad_pdfs(api_client: TestClient) -> None:
    tony_tok = login_token(api_client, "Tony", "password123")
    sam_tok = login_token(api_client, "Sam", "financepass")

    pdf_bytes = _make_minimal_pdf("Project Nova launches on May 5, 2026 via Nebula cluster.")
    up_resp = api_client.post(
        "/documents/upload",
        headers={"Authorization": f"Bearer {tony_tok}"},
        files={"file": ("project_nova.pdf", pdf_bytes, "application/pdf")},
        data={"department": "engineering"},
    )
    assert up_resp.status_code == 200
    assert up_resp.json()["filename"] == "project_nova.pdf"
    assert up_resp.json()["chunks_indexed"] >= 1

    # Engineering user can query PDF content and gets Page 1 citation
    chat_tony = api_client.post(
        "/chat",
        headers={"Authorization": f"Bearer {tony_tok}"},
        json={"message": "When does Project Nova launch and which cluster does it use?"},
    )
    assert chat_tony.status_code == 200
    assert "May 5, 2026" in chat_tony.json()["answer"]
    assert any(
        s["source_file"] == "project_nova.pdf" and s["section"] == "Page 1"
        for s in chat_tony.json()["sources"]
    )

    # Finance user cannot access engineering PDF
    chat_sam = api_client.post(
        "/chat",
        headers={"Authorization": f"Bearer {sam_tok}"},
        json={"message": "When does Project Nova launch?"},
    )
    assert chat_sam.status_code == 200
    assert chat_sam.json()["answer"] == REFUSAL_MESSAGE
    assert chat_sam.json()["sources"] == []

    # Corrupt PDF rejected
    bad_pdf = api_client.post(
        "/documents/upload",
        headers={"Authorization": f"Bearer {tony_tok}"},
        files={"file": ("broken.pdf", b"%PDF-1.4\nnot-a-real-pdf", "application/pdf")},
    )
    assert bad_pdf.status_code == 400

    # Image-only / no-text PDF rejected
    blank_pdf = api_client.post(
        "/documents/upload",
        headers={"Authorization": f"Bearer {tony_tok}"},
        files={"file": ("blank.pdf", _make_minimal_pdf(""), "application/pdf")},
    )
    assert blank_pdf.status_code == 400


def test_upload_accepts_realistic_filenames_and_rejects_excess_length(api_client: TestClient) -> None:
    tony_tok = login_token(api_client, "Tony", "password123")
    headers = {"Authorization": f"Bearer {tony_tok}"}

    for realistic_name in (
        "Q4 Report (Final) & Notes [v2].pdf",
        "Screenshot 2026-12-09 at 11.10.44\u202fAM.pdf",
        "_draft_spec,v1+2.md",
    ):
        content = (
            _make_minimal_pdf("Realistic filename upload works.")
            if realistic_name.endswith(".pdf")
            else b"# Draft\nRealistic filename works.\n"
        )
        resp = api_client.post(
            "/documents/upload",
            headers=headers,
            files={"file": (realistic_name, content, "application/octet-stream")},
        )
        assert resp.status_code == 200, f"Expected 200 for {realistic_name!r}, got {resp.text}"

    too_long = ("a" * 260) + ".pdf"
    long_resp = api_client.post(
        "/documents/upload",
        headers=headers,
        files={"file": (too_long, _make_minimal_pdf("Too long"), "application/pdf")},
    )
    assert long_resp.status_code == 400


def test_explain_uploaded_pdf_natural_phrases_and_rbac(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_placeholder_key_for_unit_test_123456")
    get_settings.cache_clear()

    def _fake_llm(messages: list[dict[str, str]]) -> str:
        user_msg = messages[-1]["content"]
        if "Alpha roadmap" in user_msg:
            return "Alpha roadmap covers Q1 API gateway upgrades [Page 1]."
        if "Beta handbook" in user_msg:
            return "Beta handbook covers SRE on-call rotations [Page 1]."
        return "I don't have enough information in the documents available to your role."

    monkeypatch.setattr("app.rag._call_active_llm", _fake_llm)

    tony_tok = login_token(api_client, "Tony", "password123")
    sam_tok = login_token(api_client, "Sam", "financepass")
    tony_headers = {"Authorization": f"Bearer {tony_tok}"}

    api_client.post(
        "/documents/upload",
        headers=tony_headers,
        files={"file": ("alpha_roadmap.pdf", _make_minimal_pdf("Alpha roadmap covers Q1 API gateway upgrades."), "application/pdf")},
        data={"department": "engineering"},
    )
    api_client.post(
        "/documents/upload",
        headers=tony_headers,
        files={"file": ("beta_handbook.pdf", _make_minimal_pdf("Beta handbook covers SRE on-call rotations."), "application/pdf")},
        data={"department": "engineering"},
    )

    # Generic phrasing picks the latest uploaded PDF
    for phrase in ("i uploaded a pdf explain me", "explain pdf uploaded", "explain"):
        resp = api_client.post("/chat", headers=tony_headers, json={"message": phrase})
        assert resp.status_code == 200
        assert "Beta handbook" in resp.json()["answer"]
        assert any(s["source_file"] == "beta_handbook.pdf" for s in resp.json()["sources"])

    # Naming a specific upload picks that document
    named = api_client.post(
        "/chat",
        headers=tony_headers,
        json={"message": "explain the alpha_roadmap pdf"},
    )
    assert named.status_code == 200
    assert "Alpha roadmap" in named.json()["answer"]
    assert any(s["source_file"] == "alpha_roadmap.pdf" for s in named.json()["sources"])

    # Unauthorized role gets refusal without seeing engineering uploads
    denied = api_client.post(
        "/chat",
        headers={"Authorization": f"Bearer {sam_tok}"},
        json={"message": "i uploaded a pdf explain me"},
    )
    assert denied.status_code == 200
    assert denied.json()["answer"] == REFUSAL_MESSAGE
    assert denied.json()["sources"] == []


def test_upload_scanned_image_pdf_uses_ocr(api_client: TestClient) -> None:
    img = Image.new("RGB", (900, 220), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=28)
    draw.text((40, 80), "Scanned Policy: Aurora Gateway Timeout 45s", fill="black", font=font)
    pdf_buf = io.BytesIO()
    img.save(pdf_buf, format="PDF")

    tony_tok = login_token(api_client, "Tony", "password123")
    headers = {"Authorization": f"Bearer {tony_tok}"}

    up = api_client.post(
        "/documents/upload",
        headers=headers,
        files={"file": ("scanned_policy.pdf", pdf_buf.getvalue(), "application/pdf")},
        data={"department": "engineering"},
    )
    assert up.status_code == 200
    assert up.json()["chunks_indexed"] >= 1

    q = api_client.post(
        "/chat",
        headers=headers,
        json={"message": "What is the Aurora Gateway Timeout in scanned_policy.pdf?"},
    )
    assert q.status_code == 200
    assert "45s" in q.json()["answer"]
    assert any(s["source_file"] == "scanned_policy.pdf" for s in q.json()["sources"])




"""Tests for Markdown heading chunking, CSV header repetition, metadata, and idempotency."""

from pathlib import Path

from qdrant_client import QdrantClient

from app.ingest import (
    build_chunks_for_directory,
    chunk_csv,
    chunk_csv_text,
    chunk_markdown,
    get_embedding_model,
    get_model_max_seq_length,
    run_ingestion,
)


def test_markdown_splits_atx_and_setext_headings() -> None:
    md = (
        "# Annual Report\n\n"
        "Executive Summary:\n"
        "------------------\n"
        "Revenue grew 25%.\n\n"
        "## Expense Breakdown\n"
        "Vendor costs reached $30M.\n"
    )
    chunks = chunk_markdown(md, source_file="report.md")
    sections = [sec for sec, _ in chunks]
    assert any("Executive Summary" in s for s in sections)
    assert any("Expense Breakdown" in s for s in sections)


def test_csv_repeats_header_in_every_chunk(tmp_path: Path) -> None:
    csv_file = tmp_path / "employees.csv"
    header = "employee_id,full_name,department,salary"
    rows = [f"E{i},Employee Name {i},Engineering,{100000 + i}" for i in range(60)]
    csv_file.write_text("\n".join([header, *rows]), encoding="utf-8")

    chunks = chunk_csv(csv_file, max_tokens=150, overlap_rows=2)
    assert len(chunks) > 1
    for _, text in chunks:
        assert text.startswith("Columns: employee_id | full_name | department | salary")


def test_dataset_chunks_have_required_metadata() -> None:
    data_dir = Path(__file__).resolve().parent.parent / "data"
    records = build_chunks_for_directory(data_dir)
    assert len(records) > 50
    for rec in records:
        assert rec.department in {"engineering", "finance", "general", "hr", "marketing"}
        assert rec.source_file
        assert rec.section
        assert "c_level" in rec.allowed_roles
        if rec.department == "general":
            assert {"engineering", "finance", "general", "hr", "marketing", "c_level"} <= set(rec.allowed_roles)
        else:
            assert rec.department in rec.allowed_roles


def test_ingestion_is_idempotent(tmp_path: Path) -> None:
    dept_dir = tmp_path / "engineering"
    dept_dir.mkdir(parents=True)
    doc = dept_dir / "arch.md"
    doc.write_text("# Architecture\n\n## Services\nFinBot uses Qdrant and FastAPI.\n", encoding="utf-8")

    client = QdrantClient(":memory:")
    try:
        res1 = run_ingestion(data_dir=tmp_path, client=client, collection_name="test_idem")
        res2 = run_ingestion(data_dir=tmp_path, client=client, collection_name="test_idem")
        assert res1["total_indexed"] == res2["total_indexed"]
        assert res2["stale_deleted"] == 0

        # Verify shrinking/removing a file prunes stale chunks
        doc.unlink()
        res3 = run_ingestion(data_dir=tmp_path, client=client, collection_name="test_idem")
        assert res3["total_indexed"] == 0
        assert res3["stale_deleted"] == res1["total_indexed"]
    finally:
        client.close()


def test_no_chunk_exceeds_embedding_max_seq_length_including_header() -> None:
    model = get_embedding_model()
    max_seq_len = get_model_max_seq_length(model)
    tokenizer = model.tokenizer

    # Oversized markdown section with subword-heavy identifiers and long breadcrumb
    long_section = "# Engineering > Sub-Architecture > Tokenization Stress Test\n" + (
        "FINEMP1012_k8s_microservice_tls13_aes256_kms " * 80
    )
    md_chunks = chunk_markdown(long_section, source_file="very_long_engineering_spec_v2.md")
    assert len(md_chunks) > 1
    for section, text in md_chunks:
        assert text.startswith(f"[very_long_engineering_spec_v2.md | {section}]")
        tok_count = len(tokenizer.encode(text, add_special_tokens=True))
        assert tok_count <= max_seq_len

    # Oversized CSV rows + repeated header
    csv_header = "employee_id,full_name,department,email,notes"
    csv_rows = [
        f"FINEMP{1000 + i},Employee_{i},Engineering,emp{i}@finsolve.com," + ("token_dense_payload " * 15)
        for i in range(10)
    ]
    csv_chunks = chunk_csv_text("\n".join([csv_header, *csv_rows]))
    assert len(csv_chunks) > 1
    for _, text in csv_chunks:
        assert text.startswith("Columns: employee_id | full_name | department | email | notes")
        tok_count = len(tokenizer.encode(text, add_special_tokens=True))
        assert tok_count <= max_seq_len

    # Full dataset corpus check
    data_dir = Path(__file__).resolve().parent.parent / "data"
    for rec in build_chunks_for_directory(data_dir):
        tok_count = len(tokenizer.encode(rec.text, add_special_tokens=True))
        assert tok_count <= max_seq_len, (
            f"Chunk {rec.source_file} ({rec.section}) has {tok_count} > {max_seq_len} tokens"
        )


def test_run_ingestion_prints_model_max_seq_length(tmp_path: Path, capsys) -> None:
    dept_dir = tmp_path / "general"
    dept_dir.mkdir(parents=True)
    (dept_dir / "note.md").write_text("# Policy\nAll employees receive paid time off.\n", encoding="utf-8")

    client = QdrantClient(":memory:")
    try:
        run_ingestion(data_dir=tmp_path, client=client, collection_name="test_print_seq")
    finally:
        client.close()

    captured = capsys.readouterr()
    expected_len = get_model_max_seq_length(get_embedding_model())
    assert f"max_seq_length={expected_len}" in captured.out

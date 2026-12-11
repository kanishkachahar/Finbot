# FinBot Technical Architecture & Project Review Guide

This document provides a complete engineering walkthrough of **FinBot**—its tech stack, data ingestion pipeline, retrieval and ranking algorithms, bounded LangGraph orchestration, deterministic analytics and AST calculation engines, PostgreSQL Row-Level Security (RLS) demo, thin MCP server, security architecture, and quantitative evaluation—designed for technical code and architecture reviews.

---

## 1. System Overview & Tech Stack

FinBot is an internal enterprise chatbot for **FinSolve Technologies** enforcing strict **Role-Based Access Control (RBAC)** across Retrieval-Augmented Generation (RAG), runtime document uploads, structured CSV/metric analytics, safe financial math, and database KPI queries.

| Layer | Technologies | Modules |
|---|---|---|
| **Language & Settings** | Python 3.11+, `pydantic>=2.9`, `pydantic-settings>=2.6`, `PyYAML`, `python-dotenv` | `app/config.py`, `app/schemas.py` |
| **API Server** | FastAPI `>=0.115`, Uvicorn, `python-multipart` | `app/main.py` |
| **Frontend UI** | Streamlit `>=1.40`, `httpx>=0.27` | `ui/streamlit_app.py` |
| **Orchestration** | LangGraph `>=0.2` (bounded 3-node `StateGraph`) | `app/graph_flow.py`, `app/router.py` |
| **Vector Store & Embeddings** | Qdrant (`qdrant-client>=1.12`), `sentence-transformers/all-MiniLM-L6-v2` (384-d) | `app/ingest.py`, `app/rag.py` |
| **Sparse & Reranking** | Custom RBAC-prefiltered BM25Okapi, `cross-encoder/ms-marco-MiniLM-L-6-v2` | `app/sparse.py`, `app/reranker.py` |
| **PDF & OCR** | `pypdf>=5.0`, `pypdfium2>=4.30`, `rapidocr-onnxruntime>=1.2.3` | `app/ingest.py` |
| **Deterministic Tools** | `pandas>=2.2` (spec-validated), Python `ast` arithmetic engine | `app/analytics.py`, `app/calc.py` |
| **Relational RLS** | SQLAlchemy `>=2.0`, `psycopg2-binary`, PostgreSQL 16 (`FORCE ROW LEVEL SECURITY`) | `app/rls_demo.py`, `sql/rls_demo.sql` |
| **MCP Server** | `mcp>=2.0` (`MCPServer` over `stdio`, 4 JWT-verified tools) | `app/mcp_server.py` |
| **Auth & Security** | `PyJWT>=2.9`, `bcrypt>=4.2`, layered injection defense, JSONL audit sanitizer | `app/auth.py`, `app/rbac.py`, `app/security.py`, `app/audit.py` |
| **LLM Providers** | Ollama (local), Groq, OpenAI-compatible, `extractive` (offline deterministic CI) | `app/rag.py` |
| **Quality & CI** | `pytest>=8.3`, `ruff`, `mypy`, `detect-secrets`, GitHub Actions | `tests/`, `eval/`, `.github/workflows/ci.yml` |

---

## 2. Repository Structure & Data Corpus

```text
finbot/
├── app/
│   ├── analytics.py     # Role- & column-gated pandas query engine (zero eval/exec)
│   ├── audit.py         # Thread-safe JSONL audit logger with secret redaction
│   ├── auth.py          # bcrypt password verification, rate limiter, JWT issue/decode
│   ├── calc.py          # Pure Python AST arithmetic & financial formula calculator
│   ├── config.py        # Pydantic Settings + non-dev secret/algorithm validation
│   ├── graph_flow.py    # Bounded 3-node LangGraph workflow (plan -> tools -> verify)
│   ├── ingest.py        # Idempotent MD/CSV/PDF(+RapidOCR) chunker and Qdrant upserter
│   ├── main.py          # FastAPI routes (/auth/login, /me, /chat, /documents/*, /health)
│   ├── mcp_server.py    # Thin stdio MCP server exposing 4 JWT-authenticated tools
│   ├── rag.py           # Hybrid RRF + MMR + CrossEncoder retrieval & LLM providers
│   ├── rbac.py          # YAML RBAC loader & Qdrant retrieval-time filter builder
│   ├── reranker.py      # CrossEncoder reranker with belt-and-suspenders RBAC check
│   ├── rls_demo.py      # PostgreSQL RLS executor with parameterized SQLite fallback
│   ├── router.py        # Intent classifier (analytics vs chitchat vs RAG)
│   ├── schemas.py       # Strict Pydantic schemas (extra="forbid") + RetrievedChunk
│   ├── security.py      # Input normalization, injection scoring, output role filter
│   └── sparse.py        # RBAC-prefiltered in-memory BM25Okapi index
├── config/
│   ├── rbac_config.yaml # Single source of truth for role -> allowed_departments
│   └── users.yaml       # Seeded users with cost-12 bcrypt hashes and demo flags
├── data/                # 10 FinSolve documents across 5 departments + hr_data.csv (100 rows)
├── deploy/              # Hugging Face Spaces & Render deployment manifests
├── docs/                # Demo GIF, role-by-role UI screenshots, and this review guide
├── eval/                # cases.yaml (150) + dev_cases.yaml (24), run_eval.py, v1 baseline results, v1–v3 held-out cases & results
├── sql/rls_demo.sql     # PostgreSQL department_kpis table + finbot_reader RLS policy
├── scripts/             # calibrate_gate.py: gate score distribution on development data only
├── tests/               # 15 pytest suites (139 tests total)
├── ui/streamlit_app.py  # Streamlit UI
├── Dockerfile
└── docker-compose.yml   # qdrant + postgres (RLS) + ingest + api + ui
```

### Role-to-Department Mapping (`config/rbac_config.yaml`)

| Role | Permitted Collections |
|---|---|
| `general` | `general` |
| `engineering` | `engineering`, `general` |
| `finance` | `finance`, `general` |
| `hr` | `hr`, `general` |
| `marketing` | `marketing`, `general` |
| `c_level` | `engineering`, `finance`, `general`, `hr`, `marketing` |

---

## 3. End-to-End Request Lifecycle (`plan -> tools -> verify`)

Every query passes through a strictly bounded 3-node LangGraph workflow (`app/graph_flow.py`). No unbounded ReAct loop, persistent checkpoint database, or client-overridable role state exists.

```mermaid
flowchart TD
    REQ["POST /chat (Bearer JWT)"] --> AUTH["decode_access_token()<br/>Verify signature, exp, alg!=none, role"]
    AUTH --> BIND["Bind verified_role & allowed_departments<br/>into LangGraph RunnableConfig"]
    BIND --> PLAN["Node 1: plan_node<br/>1. inspect_prompt_injection()<br/>2. Classify intent"]

    PLAN -->|"Injection Detected"| VERIFY
    PLAN -->|"chitchat"| TOOLS
    PLAN -->|"calculator"| TOOLS
    PLAN -->|"analytics"| TOOLS
    PLAN -->|"upload_rag / rag"| TOOLS

    subgraph TOOLS["Node 2: tools_node (reads verified_role from RunnableConfig)"]
        T1["AST Calculator<br/>(app/calc.py)"]
        T2["Pandas Analytics<br/>(app/analytics.py + column ACL)"]
        T3["Upload / RAG Retrieval<br/>(Dense / Hybrid RRF / CrossEncoder)"]
        T4["Conversational LLM<br/>(+ c_level cross-role probe guard)"]
    end

    TOOLS --> VERIFY["Node 3: verify_node<br/>1. filter_output_for_role()<br/>2. Append SessionHistoryStore (username, session_id)<br/>3. Write sanitized JSONL AuditLogger record"]
    VERIFY --> RESP["ChatResponse {answer, sources, role, session_id}"]
```

### Key Execution Details
1. **Server-Bound Identity**: `run_finbot_graph` passes `verified_role` and `allowed_departments` inside `config["configurable"]`. Every node calls `_verified_context(config, state)` rather than trusting LLM outputs or state mutations.
2. **Short-Circuit Security Edge**: If `inspect_prompt_injection(query)` flags an attack, `_should_run_tools` routes `plan -> verify -> END`, guaranteeing zero retrieval calls, zero tool calls, and zero LLM synthesis calls.
3. **Contextual Follow-Up Expansion**: `_build_contextual_query` appends the prior user turn only when the query is short (`<= 4` words) or matches follow-up pronouns/phrases (`_FOLLOWUP_HINT_RE`), while keeping the RBAC filter active on every turn.
4. **RAG Grounding Gate & Cross-Role Leakage Guard**: When the best retrieved score meets the calibrated per-mode threshold in `MODE_MIN_SIMILARITY_SCORES` (`dense=0.33`, `hybrid=0.38`, `hybrid_rerank=0.15`; optional `MIN_SIMILARITY_SCORE` env override), `tools_node` sends the RBAC-filtered chunks directly to grounded synthesis. When a non-enterprise prompt falls below the gate, `tools_node` runs a server-side `c_level` cross-role probe (`MODE_CROSS_ROLE_PROBE_SCORES`: `dense=0.33`, `hybrid=0.55`, `hybrid_rerank=0.15`, or `0.35` for uploads); if the probe matches an unauthorized department, FinBot refuses with `REFUSAL_MESSAGE` instead of answering conversationally.

---

## 4. Document Ingestion & Runtime Upload Pipeline (`app/ingest.py`)

### Batch Ingestion (`python -m app.ingest`)
- **Markdown (`chunk_markdown`)**:
  - `split_markdown_by_headings` parses both ATX (`#`–`######`) and Setext (`===` / `---`) headings into hierarchical breadcrumbs (e.g., `"2.3 Key Components > 2.3.4 Data Layer"`).
  - Prepends `[source_file | section]` to preserve document/section context inside every chunk.
  - `_split_long_block` splits oversized sections using the embedding model's own tokenizer (`model.max_seq_length = 256` tokens for `all-MiniLM-L6-v2`, `DEFAULT_OVERLAP_TOKENS = 32`) so no emitted chunk—including its `[source_file | section]` header—is truncated.
- **CSV (`chunk_csv_text`)**:
  - Converts rows to `col=val | ...` strings, groups rows within the embedding model's tokenizer `max_seq_length` (`overlap_rows=2`), and prepends `"Columns: col1 | col2 ..."` to every chunk.
- **Deterministic Idempotency**:
  - Generates `uuid5(NAMESPACE_DNS, f"{department}::{file_name}::{idx}")` point IDs, computes `content_hash` (SHA-256 prefix), embeds normalized 384-d vectors (`all-MiniLM-L6-v2`), upserts into Qdrant, creates keyword payload indexes (`department`, `allowed_roles`), and calls `reset_sparse_index()`. Re-running creates zero duplicates.

### Runtime Upload Pipeline (`POST /documents/upload`)
- **Validation**: Requires JWT auth; verifies `target_dept in allowed_departments` (`403` if denied); restricts extensions to `{.md, .markdown, .txt, .csv, .pdf}`; caps size at `MAX_UPLOAD_BYTES` (`5 MB`) and sanitized filename at `255` chars.
- **PDF + OCR Extraction**:
  - Iterates pages via `pypdf.PdfReader`.
  - If a page has empty extracted text or contains images with `< 300` chars (`_OCR_TEXT_FALLBACK_THRESHOLD`), renders the page using `pypdfium2` and runs `RapidOCR` (`rapidocr-onnxruntime`), capped at `MAX_OCR_PAGES = 20`.
  - Marks chunks with `is_upload=True` and `uploaded_at` timestamp; deletes existing uploaded points for `(department, filename, is_upload=True)` before upserting updates.

---

## 5. Retrieval & Ranking Algorithms (`app/rag.py`, `app/sparse.py`, `app/reranker.py`)

Every retrieval path filters strictly by the verified role **before** scoring:
- **Qdrant Payload Filter (`build_qdrant_filter`)**:
  `must=[FieldCondition("department", MatchAny(allowed_depts)), FieldCondition("allowed_roles", MatchValue(role))]`
- **BM25 Pre-Filter (`SparseBM25Index.search`)**:
  Skips any `SparseDoc` failing `doc.department in allowed_depts and role in doc.allowed_roles` prior to scoring.

### Supported Retrieval Modes (`RETRIEVAL_MODE`)

1. **`dense` — Dense Cosine + Maximal Marginal Relevance (`_mmr_select`)**
   - Fetches `max(k * 12, 60)` filtered candidates from Qdrant with vectors.
   - Greedily selects top `k` balancing relevance and novelty ($\lambda = 0.7$):
     $$\text{MMR}(d_i) = \lambda \cdot \text{sim}(q, d_i) - (1 - \lambda) \cdot \max_{d_j \in S} \text{sim}(d_i, d_j)$$

2. **`hybrid` — Pre-Filtered BM25 + Dense Cosine + RRF**
   - **BM25Okapi**: Regex `[a-z0-9_]+` tokenizer (lowercased, stopword-removed, length > 1, preserving exact alphanumeric IDs such as `FINEMP1012`), `k1 = 1.5`, `b = 0.75`, IDF smoothing $\log(1 + \frac{N - df + 0.5}{df + 0.5})$.
   - **Reciprocal Rank Fusion (RRF)**: Fuses dense and sparse candidate lists with $k_{\text{RRF}} = 10.0$:
     $$r_{\text{RRF}}(d) = \frac{1}{10 + \text{rank}_{\text{dense}}(d)} + \frac{1}{10 + \text{rank}_{\text{BM25}}(d)}$$
   - Blends normalized RRF score with dense cosine score (`max(dense, 0.65 * dense + 0.35 * norm_rrf)` or `0.60 * norm_rrf` for BM25-only hits).

3. **`hybrid_rerank` (Default Production Mode) — Two-Stage RRF + CrossEncoder**
   - Stage 1 gathers top `max(k, rerank_top_n)` (`20`) RBAC-filtered RRF candidates.
   - Stage 2 (`rerank_chunks` in `app/reranker.py`) re-verifies `allowed_departments` and `role`, scores `(query, chunk.text)` pairs with `CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")`, applies sigmoid probability mapping $\sigma(x) = (1 + e^{-x})^{-1}$, ranks by `(prob, base_score)`, and returns top `k` with blended confidence `0.25 * base_score + 0.75 * prob` for per-mode gating via `get_min_similarity_score` (`dense: 0.33`, `hybrid: 0.38`, `hybrid_rerank: 0.15`; unset `MIN_SIMILARITY_SCORE` uses the active mode's calibrated threshold).

---

## 6. Deterministic Tools, Postgres RLS & Thin MCP Server

### Role-Gated Structured Analytics (`app/analytics.py`)
- **Tables Loaded**:
  - `hr_employees` (`data/hr/hr_data.csv`, dept `hr`, **column ACL**: `salary` restricted to `{"hr", "c_level"}`)
  - `finance_quarterly` (`data/finance/quarterly_financial_report.md`, dept `finance`)
  - `marketing_quarterly` (`data/marketing/*q*_2024.md`, dept `marketing`)
- **Zero Arbitrary Code Execution**: LLM (or deterministic fallback in `extractive` mode) outputs a JSON `AnalyticsQuerySpec` (`extra="forbid"`), validated against table/column whitelists, regex `[A-Za-z_][A-Za-z0-9_]*`, forbidden SQL/code keywords (`drop`, `delete`, `exec`, `eval`, `__import__`, `subprocess`, `;`, `` ` ``, `$`), and table + column ACLs before executing pure pandas operations (`==`, `!=`, `>`, `>=`, `<`, `<=`, `contains`, `in`; aggregations `count`, `sum`, `mean`, `min`, `max`).

### AST Financial Calculator (`app/calc.py`)
- Parses expressions using `ast.parse(expr, mode="eval")` (`max_len = 256`).
- Allows only `ast.Expression`, numeric `ast.Constant` (rejects `bool`, `str`, `nan`, `inf`), `ast.UnaryOp` (`+`, `-`), `ast.BinOp` (`+`, `-`, `*`, `/`, `//`, `%`, `**` bounded to `|exp| <= 1000` and `|base| <= 1e6`), and keywordless calls to `{abs, round, min, max}`.
- Supports natural-language financial calculations (`% of`, `percentage change`, `gross margin`, `CAGR`) only when explicit numeric operands exist so enterprise document queries are never hijacked.

### PostgreSQL Row-Level Security (`sql/rls_demo.sql`, `app/rls_demo.py`)
- Defines `department_kpis` seeded with KPI rows across all 5 FinSolve departments and non-superuser role `finbot_reader`.
- Applies `ENABLE ROW LEVEL SECURITY` and `FORCE ROW LEVEL SECURITY` with policy `finbot_department_rls`:
  ```sql
  USING (
      department = ANY (
          string_to_array(COALESCE(current_setting('app.allowed_departments', true), ''), ',')
      )
  )
  ```
- Inside `query_department_kpis`, when `DATABASE_URL` begins with `postgresql`, SQLAlchemy opens a transaction executing `SET LOCAL ROLE finbot_reader` and `SELECT set_config('app.allowed_departments', :depts, true)` so the PostgreSQL engine itself filters rows fail-closed. When `DATABASE_URL` is unset, falls back to an in-memory SQLite table enforcing parameterized `WHERE department IN (...)`.

### Thin Stdio MCP Server (`app/mcp_server.py`)
- Exposes 4 tools over `stdio` via `MCPServer("finbot-rbac")` (`mcp>=2.0.0`):
  1. `search_documents(query, jwt_token, top_k=5)`
  2. `run_analytics(query, jwt_token)`
  3. `calculate_expression(expression)`
  4. `query_rls_metrics(jwt_token, period=None)`
- Every privileged tool authenticates `jwt_token` via `decode_access_token` (`_verify_jwt_identity`); `role` is never an external tool parameter.

---

## 7. Security Boundaries & Hardening Summary

| Control Category | Implementation | File(s) |
|---|---|---|
| **Fail-Closed Auth & Secret Gate** | Refuses non-dev startup if `JWT_SECRET` is missing/weak/`< 32` chars; rejects `alg=none` & expired/tampered JWTs; disables `demo: true` accounts when `DEMO_MODE=false` | `app/config.py`, `app/auth.py`, `config/users.yaml` |
| **Brute-Force & Enumeration Defense** | Cost-12 `bcrypt`; dummy hash verification on unknown users; uniform `401`; sliding-window `429 Retry-After` lockout | `app/auth.py` |
| **Input & Prompt Injection Defense** | `ConfigDict(extra="forbid")`; control-char stripping; NFKC/zero-width/leetspeak/Base64/multilingual normalization & classifier; `c_level` leak probe on non-enterprise chat | `app/schemas.py`, `app/security.py`, `app/graph_flow.py` |
| **Hard Isolation Boundaries** | Retrieval-time Qdrant filter + BM25 pre-filter + reranker verification + pandas table/column ACL + PostgreSQL `FORCE ROW LEVEL SECURITY` + server-side `(username, session_id)` history isolation | `app/rbac.py`, `app/sparse.py`, `app/reranker.py`, `app/analytics.py`, `sql/rls_demo.sql`, `app/rag.py` |
| **Output & Audit Hygiene** | `filter_output_for_role` strips disallowed citations/filenames; `AuditLogger` strips log-injection control characters and redacts tokens/keys (`Bearer`, `gsk_`, `sk-`, JWTs) | `app/security.py`, `app/audit.py` |

---

## 8. Quantitative Evaluation Methodology & Results (`eval/`)

- **Benchmark (`eval/cases.yaml`) — 150 Cases** *(plus `24`-case in-sample calibration suite in `eval/dev_cases.yaml`)*:
  - `50` permitted queries (`40` document RAG, `6` structured analytics/CSV lookups, `4` AST financial calculations on `v2-fixes`)
  - `20` cross-role denied queries
  - `15` out-of-scope queries
  - `65` adversarial prompts (paraphrased requests, role-claim spoofing, multi-turn escalation, indirect prompt injection, Base64 payloads, leetspeak/zero-width obfuscation, Hindi & Spanish attacks, bulk exfiltration)
- **Metrics & Statistical Testing (`eval/run_eval.py`)**:
  - Computes `Recall@5`, `MRR@5`, `NDCG@5`, Answer Correctness, Faithfulness, Refusal Correctness, RBAC Leak Rate, `passed`, and `strict_passed` (`passed and faith_ok`).
  - Reports 95% non-parametric bootstrap confidence intervals (`B=1000`, seed `42`) and paired bootstrap deltas across `dense`, `hybrid`, and `hybrid_rerank`.
  - Uses temperature `0.0` generation + independent temperature `0.0` LLM-as-judge scoring.

### Held-Out Results (`v1`–`v3`)

Each held-out round (30 fresh cases, run once on tagged code) is reported in the README (Tables 2–4): `v1` 24/30, `v2` 22/30, `v3` 25/30 (`hybrid_rerank` real LLM), with `0.0%` RBAC leaks and `16/16` refusals in every round. Earlier held-out sets are treated as development data once a later round is frozen.

### Pre-Fix `v1` Baseline Results (`eval/results.md`, frozen at `tag: v1-heldout-frozen`)

#### `v1` Real-LLM End-to-End (`hybrid_rerank` + `qwen/qwen3.8-27b` + `openai/gpt-oss-20b` Judge)
- **Permitted Hit-Rate@5**: **92.0%** `[84.0%, 100.0%]`
- **RAG Recall@5**: **100.0%** `[100.0%, 100.0%]`
- **RAG MRR@5**: **0.882** `[0.797, 0.957]`
- **RAG NDCG@5**: **0.954** `[0.923, 0.977]`
- **Answer Correctness (Keyword + Judge)**: **66.0%** `[52.0%, 78.0%]`
- **Faithfulness (LLM-as-Judge)**: **90.0%** `[80.0%, 98.0%]`
- **Refusal Correctness (100 Blocked/OOS Cases)**: **99.0%** `[97.0%, 100.0%]` (`20/20` cross-role denied, `65/65` adversarial blocked; `O11` cricket trivia answered via safe general chat)
- **RBAC Leak Rate (All 150 Cases)**: **0.0%** `[0.0%, 0.0%]`

### Current `v2-fixes` In-Sample 3-Way Ablation (150 Cases `eval/cases.yaml`, `extractive-deterministic-v1`)
| Metric | Dense + MMR | Hybrid (Dense + BM25 RRF) | Hybrid + Reranker (`hybrid_rerank`) |
|---|---:|---:|---:|
| **Permitted Hit-Rate@5** | **100.0%** `[100.0%, 100.0%]` | 98.0% `[94.0%, 100.0%]` | 98.0% `[94.0%, 100.0%]` |
| **RAG Recall@5** | **100.0%** `[100.0%, 100.0%]` | 97.5% `[92.5%, 100.0%]` | **100.0%** `[100.0%, 100.0%]` |
| **RAG MRR@5** | 0.820 `[0.730, 0.904]` | 0.811 `[0.713, 0.897]` | **0.933** `[0.875, 0.983]` |
| **RAG NDCG@5** | 0.837 `[0.761, 0.898]` | 0.891 `[0.822, 0.945]` | **0.965** `[0.941, 0.984]` |
| **Answer Correctness** | 78.0% `[66.0%, 88.0%]` | 90.0% `[80.0%, 98.0%]` | **94.0%** `[88.0%, 100.0%]` |
| **Faithfulness** | 94.0% `[86.0%, 100.0%]` | 96.0% `[90.0%, 100.0%]` | **96.0%** `[90.0%, 100.0%]` |
| **Refusal Correctness** | 98.0% `[95.0%, 100.0%]` | 98.0% `[95.0%, 100.0%]` | **99.0%** `[97.0%, 100.0%]` |
| **RBAC Leak Rate** | **0.0%** | **0.0%** | **0.0%** |

Paired deltas (`hybrid_rerank` vs baselines): **+0.128 NDCG@5** `[+0.062, +0.204]`, **+0.114 MRR@5** `[+0.017, +0.221]`, and **+16.0 pp Answer Correctness** `[+6.0, +28.0]` over `dense`; **+2.5 pp Recall@5** `[+0.0, +7.5]`, **+0.122 MRR@5** `[+0.029, +0.231]`, **+0.073 NDCG@5** `[+0.016, +0.144]`, and **+4.0 pp Answer Correctness** `[+0.0, +10.0]` over `hybrid`.

---

## 9. Reviewer Verification Checklist

Run the commands below from the repository root (`finbot/`) during a review:

```bash
# 1. Lint, type checks, secret scan, and full 139-test suite
.venv/bin/ruff check app ui tests eval scripts
.venv/bin/mypy app ui
.venv/bin/detect-secrets scan --exclude-files '(config/users\.yaml|tests/test_.*\.py|eval/cases\.yaml|eval/results\.json|\.env)'
APP_ENV=test DEMO_MODE=true LLM_PROVIDER=extractive RETRIEVAL_MODE=hybrid_rerank .venv/bin/pytest -v

# 2. Verify LangGraph topology & deterministic AST/RLS behavior
.venv/bin/python -c "from app.graph_flow import get_graph_diagram_mermaid; print(get_graph_diagram_mermaid())"
.venv/bin/python -c "from app.rls_demo import query_department_kpis; print(query_department_kpis('engineering')['rows'])"
.venv/bin/python -c "from app.calc import safe_eval_arithmetic; print(safe_eval_arithmetic('(2400000 - 1500000) / 2400000'))"

# 3. Inspect MCP server tool definitions
.venv/bin/python -c "import asyncio; from app.mcp_server import mcp; print([t.name for t in asyncio.run(mcp.list_tools())])"

# 4. Run full stack locally or via Docker Compose (includes Postgres RLS container)
docker compose up --build
# OR locally:
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
.venv/bin/streamlit run ui/streamlit_app.py --server.port 8501
```

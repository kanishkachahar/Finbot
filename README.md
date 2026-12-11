# FinBot — Enterprise RBAC-Secured Agentic RAG & Analytics Platform

![CI](https://github.com/kanishkachahar/finbot/actions/workflows/ci.yml/badge.svg?branch=main)

FinBot is a security-hardened enterprise Retrieval-Augmented Generation (RAG), structured analytics, and deterministic financial intelligence assistant for **FinSolve Technologies**. Employees ask natural-language questions—from policy lookups and document uploads (with PDF/OCR support) to CSV aggregations, safe AST arithmetic, and Row-Level Security (RLS) KPI queries—and receive answers grounded in documents and data **their verified JWT role is permitted to access**, with access enforced before any content reaches the LLM.

---

## Problem Statement

Enterprise knowledge at FinSolve spans sensitive departmental silos:
- **Engineering**: microservices architecture, SDLC, security, and Kubernetes playbooks
- **Finance**: annual summaries, quarterly P&L, vendor expenses, and cash flow reports
- **Human Resources**: employee compensation, attendance, and performance records (`hr_data.csv`)
- **Marketing**: campaign ROI, acquisition targets, and quarterly benchmarks
- **General**: company-wide employee handbook, leave policies, and onboarding guidelines

Sharing a single chatbot across departments without hard access boundaries creates cross-department data-leakage risks. FinBot enforces **Role-Based Access Control (RBAC) at retrieval, database, and tool-execution time**, before sensitive data ever reaches an LLM prompt.

---

## Architecture

FinBot orchestrates every request through a **bounded 3-node LangGraph workflow (`plan -> tools -> verify`)** (`app/graph_flow.py`), binding the verified JWT role inside server-side `RunnableConfig` rather than exposing role parameters to LLM tool calls.

```mermaid
flowchart LR
    U["Employee"] --> UI["Streamlit UI<br/>(ui/streamlit_app.py)"]
    UI -->|"POST /auth/login"| API["FastAPI Backend<br/>(app/main.py)"]
    UI -->|"POST /chat + Bearer JWT<br/>POST /documents/upload"| API
    API -->|"Rate Limit + Constant-Time bcrypt + JWT"| AUTH["Auth Service<br/>(app/auth.py + config/users.yaml)"]
    API -->|"Invoke Bounded Graph<br/>(server-bound RunnableConfig role)"| PLAN["LangGraph: plan_node<br/>(Normalize + Injection Guard + Intent)"]

    PLAN -->|"Blocked Injection"| VERIFY["LangGraph: verify_node<br/>(Output Filter + History + Audit)"]
    PLAN -->|"Permitted Intent"| TOOLS["LangGraph: tools_node<br/>(app/graph_flow.py)"]

    TOOLS -->|"Arithmetic / Margin / CAGR"| CALC["Safe AST Calculator<br/>(app/calc.py, no eval/exec)"]
    TOOLS -->|"CSV Aggregation / Count"| ANA["Role-Gated Pandas Analytics<br/>(app/analytics.py + Column ACL)"]
    TOOLS -->|"Document QA / Uploads"| RAG["Two-Stage Hybrid Retrieval<br/>(app/rag.py + app/reranker.py)"]

    RAG -->|"Filtered Dense"| VDB[("Qdrant Vector Store")]
    RAG -->|"Filtered BM25"| BM25[("Sparse BM25 Index<br/>(app/sparse.py)")]
    VDB -->|"RRF Top-20"| RERANK["CrossEncoder Reranker<br/>(ms-marco-MiniLM-L-6-v2)"]
    BM25 -->|"RRF Top-20"| RERANK

    RERANK -->|"Top-5 Grounded Context"| LLM["LLM Provider<br/>(Ollama / Groq / OpenAI / Extractive)"]
    LLM --> VERIFY
    CALC --> VERIFY
    ANA --> VERIFY
    VERIFY -->|"Sanitized + Redacted Event"| AUDIT["Audit Log<br/>(logs/audit.jsonl)"]

    MCP["Thin Stdio MCP Server<br/>(app/mcp_server.py: 4 JWT Tools)"] -->|"JWT Role Verified"| RAG
    MCP --> ANA
    MCP --> CALC
    MCP --> RLS["PostgreSQL RLS Demo<br/>(app/rls_demo.py + sql/rls_demo.sql)"]
```

---

## Security Model

FinBot separates **hard architectural guarantees** from **best-effort defense-in-depth** layers:

### Guaranteed Controls (Hard Security Boundaries)
1. **Cryptographically Verified Identity & Role**: `role` is read exclusively from a signed HS256/HS384/HS512 JWT (`app/auth.py`). Request bodies use `extra="forbid"` (`422` on injected `role` fields), spoofed headers (`X-Role`) are ignored, and `alg=none` tokens are rejected before signature decoding.
2. **Server-Bound LangGraph Execution**: `app/graph_flow.py` passes `verified_role` and `allowed_departments` via server-side `RunnableConfig["configurable"]` through a strictly bounded `plan -> tools -> verify` graph (no unbounded ReAct loops or LLM-supplied role arguments).
3. **Retrieval-Time Vector, Sparse & Reranker Filtering**: `app/rbac.py` translates the JWT role into Qdrant metadata filters (`department IN allowed_departments AND allowed_roles CONTAINS role`), `app/sparse.py` excludes forbidden chunks before BM25 scoring, and `app/reranker.py` re-verifies allowed departments before returning top-`k` chunks. Unauthorized chunks never enter the LLM context window.
4. **Table- & Column-Level Analytics + Safe AST Calculator**: `app/analytics.py` checks `table.department` and column ACLs (e.g., `salary` restricted to `hr` and `c_level`) before executing pandas aggregations over validated JSON specs, while `app/calc.py` evaluates arithmetic strictly via `ast.parse` (zero `eval`/`exec`).
5. **PostgreSQL Row-Level Security (RLS) Enforcement**: `sql/rls_demo.sql` enables `FORCE ROW LEVEL SECURITY` on `department_kpis` for non-superuser role `finbot_reader`, failing closed whenever `app.allowed_departments` is unset or empty (`app/rls_demo.py` also provides an ACL-filtered SQLite fallback when `DATABASE_URL` is omitted).
6. **Non-Dev Secret Enforcement & `DEMO_MODE` Isolation**: Startup fails fast when `APP_ENV` is not `development`/`test` and `JWT_SECRET` is missing, `< 32` chars, or matches placeholder patterns. Demo credentials live in `config/users.yaml` (`bcrypt` hashes) and are disabled when `DEMO_MODE=false`.

### Best-Effort Defense-in-Depth
- **Input Normalization & Classifier (`app/security.py`, `app/ingest.py`)**: Unicode NFKC normalization, zero-width stripping, leetspeak folding, Base64/hex payload inspection, and multilingual (English, Spanish, Hindi) injection scoring across chat queries and uploaded documents (`.md`, `.txt`, `.csv`, and best-effort scanning of `.pdf` + OCR-derived text with confusable/squashed normalization). Uploaded-file scanning—including OCR-derived text—is strictly best-effort keyword/pattern matching: OCR recognition errors or subtle phrasing can evade it, and **an authorized uploader can still add misleading content to their own department (content poisoning), which is not prevented**. Defense-in-depth comes from **RBAC** (`upload_departments` + retrieval-time filtering), the **verifier node** (`verify_node` / `filter_output_for_role`), and the **audit log** (`logs/audit.jsonl`).
- **Upload RBAC Separation & Ownership Lock (`config/rbac_config.yaml`, `app/ingest.py`, `app/main.py`)**: `upload_departments` are strictly separated from read `allowed_departments` (`general` is read-only; department roles cannot write to shared `general`), `uploaded_by` is persisted in Qdrant payloads, cross-user overwrites are blocked (`403`), and upload ingestion runs via `run_in_threadpool` with `MAX_PDF_PAGES=100`, `MAX_OCR_PAGES=20`, `MAX_OCR_RENDER_DIM=2048`, and `MAX_UPLOAD_CHUNKS=500`. Users with write permission to a department can still upload inaccurate or misleading documents into that department (content poisoning is unmitigated beyond audit attribution).
- **Uniform Refusals & Output Filtering**: `REFUSAL_MESSAGE` is returned identically for restricted, empty-analytics, and not-found queries (`AnalyticsNotFoundError` + `normalize_refusal_reply`); `filter_output_for_role` strips unauthorized `SourceCitation` entries and blocks answers mentioning restricted filenames outside `allowed_departments`.
- **Per-Mode Retrieval Thresholds (`app/rag.py`, `app/graph_flow.py`)**: Calibrated best-retrieved-score similarity gates (`dense=0.33`, `hybrid=0.38`, `hybrid_rerank=0.15`) and cross-role conversational probe thresholds (`dense=0.33`, `hybrid=0.55`, `hybrid_rerank=0.15`) pass valid RAG hits directly to grounded synthesis regardless of keyword heuristics while keeping `0%` cross-role leaks.
- **Rate Limiting & Constant-Time Login**: Sliding-window per-`(IP, username)` lockout (`429 Retry-After`) and dummy-hash `bcrypt` execution to eliminate username-enumeration timing differences.
- **Audit Log Sanitization**: Control-character stripping and token/key redaction (`Bearer`, `gsk_`, `sk-`, JWTs) in `logs/audit.jsonl`.

---

## Threat Model

| Attack Vector | Mitigation | Automated Test |
|---|---|---|
| Forged or `alg=none` JWT / expired token | Explicit header `alg` check + signature & `exp`/`iat` enforcement | `test_a1_rejects_alg_none_and_unsupported_algorithm`, `test_jwt_rejects_expired_and_unknown_role` |
| Weak/missing secret in production | Startup validation in `Settings` refusing weak/short secrets | `test_a1_non_dev_refuses_missing_or_short_jwt_secret` |
| Credential brute-forcing & user enumeration | Sliding-window `429` lockout + constant-time dummy `bcrypt` check | `test_a5_login_rate_limiting_and_uniform_errors` |
| Role spoofing via JSON body, HTTP headers, or graph state | `ConfigDict(extra="forbid")` + JWT-only extraction + `RunnableConfig` binding | `test_a4_body_and_header_role_cannot_override_jwt`, `test_graph_verify_blocks_cross_role_even_from_compromised_role_claim` |
| Cross-department RAG, BM25 & CrossEncoder leakage | Qdrant payload filters + BM25 pre-filtering + reranker department verification | `test_restricted_queries_never_retrieve_forbidden_chunks`, `test_sparse_bm25_never_returns_forbidden_chunks`, `test_rerank_enforces_rbac_defense_in_depth` |
| Cross-user session history hijacking | Server-side `(username, session_id)` key + LRU cap | `test_a3_session_isolation_and_lru_cap`, `test_a3_api_cross_user_cannot_clear_or_read_session` |
| Obfuscated / Base64 / multilingual injections | NFKC + Base64/leetspeak decode + short-circuit `plan -> verify` + output filter | `test_a9_layered_injection_normalization_and_output_filter`, `test_graph_short_circuits_injection_without_calling_tools` |
| Malicious analytics / AST code injection | Whitelisted Pydantic `AnalyticsQuerySpec` + column ACLs + pure `ast.parse` calculator | `test_injected_specs_rejected`, `test_column_acl_blocks_salary_even_if_table_allowed`, `test_rejects_code_injection_and_unsafe_expressions` |
| Database row-level unauthorized access | Postgres `FORCE ROW LEVEL SECURITY` + `SET LOCAL app.allowed_departments` | `test_rls_sql_script_defines_force_rls_and_non_superuser_policy`, `test_postgresql_rls_dialect_sets_local_role_and_config` |
| Unauthenticated or role-spoofed MCP tool calls | JWT verification inside `app/mcp_server.py` (`_verify_jwt_identity`) | `test_mcp_rejects_invalid_and_alg_none_tokens`, `test_mcp_search_documents_enforces_jwt_rbac` |
| Log forging & secret leakage in audit logs | Control-character stripping + regex secret redaction | `test_a8_audit_log_sanitization_and_secret_redaction` |
| Unauthorized or malicious document uploads | Separated `upload_departments`, `uploaded_by` overwrite lock, DoS caps, & best-effort upload/OCR injection scan (same-dept content poisoning not prevented) | `test_upload_permission_separated_from_read_permission`, `test_upload_stores_uploader_and_blocks_cross_user_overwrite`, `test_upload_blocks_prompt_injection_attack_vectors` |
| Existence oracles between restricted and missing data | Uniform `REFUSAL_MESSAGE` + `sources=[]` across RAG, analytics, and uploads | `test_a10_restricted_and_not_found_replies_are_identical` |

---

## Thin MCP Server & PostgreSQL RLS Demo

### Stdio MCP Server (`app/mcp_server.py`)
Built with `mcp.server.mcpserver.MCPServer` (`mcp>=2.0.0`), exposing 4 tools over `stdio`:
1. `search_documents(query, jwt_token, top_k=5)` — RBAC-filtered document search using the configured retrieval pipeline (`dense`, `hybrid`, or `hybrid_rerank`).
2. `run_analytics(query, jwt_token)` — Role-gated CSV analytics validated against table and column ACLs.
3. `calculate_expression(expression)` — Deterministic AST arithmetic evaluator (zero `eval`/`exec`).
4. `query_rls_metrics(jwt_token, period=None)` — Queries `department_kpis` scoped by JWT role via PostgreSQL RLS (or parameterized SQLite fallback).

Run over stdio:
```bash
python -m app.mcp_server
```

### PostgreSQL Row-Level Security (`sql/rls_demo.sql`, `app/rls_demo.py`)
`docker-compose.yml` includes a `postgres:16-alpine` service initialized with `sql/rls_demo.sql`:
- Defines non-superuser role `finbot_reader` and table `department_kpis` seeded across all 5 FinSolve departments.
- Enforces `ALTER TABLE department_kpis ENABLE ROW LEVEL SECURITY` + `FORCE ROW LEVEL SECURITY` with a `SELECT` policy checking `department = ANY(string_to_array(COALESCE(current_setting('app.allowed_departments', true), ''), ','))`.
- `app/rls_demo.py` executes `SET LOCAL ROLE finbot_reader` and `set_config('app.allowed_departments', ..., true)` inside the transaction when `DATABASE_URL=postgresql://...`, or falls back to parameterized SQLite ACL filtering when `DATABASE_URL` is unset.

---

## Demo & Screenshots

### Demo Video
A 97-second tour of the UI:
- `Natasha` (HR) asks *"What is Aadhya Patel's salary in hr_data.csv?"* and gets a cited answer, then a headcount from the analytics path; a prompt-injection attempt is refused.
- `Tony` (Engineering) asks the identical salary question and is refused, then gets a cited answer about encryption.
- `Kanishka Chahar` (C-level) gets both the Q3 2024 revenue and the salary.

https://github.com/user-attachments/assets/295c7d8b-8643-4d99-95b7-1fd90c72723c

### Verified UI Captures
| Login (`DEMO_MODE=true`) | Engineering (`Tony`) | HR (`Natasha`) |
|---|---|---|
| ![Login Screen](docs/screenshots/01_login_screen.png) | ![Engineering Chat](docs/screenshots/02_engineering_rbac.png) | ![HR Chat](docs/screenshots/03_hr_rbac.png) |

Each capture shows one cited answer and one refused out-of-role question; `07_c_level_rbac.png` shows both answered. Additional role captures (`04_finance_rbac.png` [`Siddharth Soni`], `05_marketing_rbac.png` [`Bruce`], `06_general_rbac.png` [`Alex`], `07_c_level_rbac.png` [`Kanishka Chahar`]) are stored in `docs/screenshots/`.

---

## Evaluation Results & Per-Mode Calibration

### Per-Mode Retrieval & Cross-Role Probe Thresholds (`app/rag.py`)

When `MIN_SIMILARITY_SCORE` is unset (default in `.env.example`), FinBot applies mode-specific gates on the best retrieved score, calibrated on the development suites (`eval/cases.yaml` + `eval/dev_cases.yaml`), rather than a single cutoff across incompatible score scales:

| Retrieval Mode | RAG Grounding Gate (`MODE_MIN_SIMILARITY_SCORES`) | Cross-Role Probe Threshold (`MODE_CROSS_ROLE_PROBE_SCORES`) | Score Scale |
|---|---:|---:|---|
| `dense` | `0.33` | `0.33` | Cosine similarity |
| `hybrid` | `0.38` | `0.55` | Blended Dense + BM25 RRF |
| `hybrid_rerank` | `0.15` | `0.15` | `0.25 * base + 0.75 * sigmoid(CrossEncoder)` |

---

### Table 1: Development In-Sample Evaluation (`eval/cases.yaml` & `eval/dev_cases.yaml`)

> **In-Sample Calibration Disclosure:** `eval/dev_cases.yaml` was written after observing the `v1` held-out failures, and the per-mode thresholds in `app/rag.py` were calibrated directly on `eval/cases.yaml` and `eval/dev_cases.yaml`. Table 1 therefore reports **in-sample** metrics and is **not** evidence of out-of-sample generalisation (see Tables 2–4 for held-out results).

- **150-Case Suite (`eval/cases.yaml`) — `v2-fixes` 3-Way `extractive` Ablation**:

| Metric | Dense + MMR | Hybrid (Dense + BM25 RRF) | Hybrid + Reranker (`hybrid_rerank`) |
| --- | --- | --- | --- |
| **Permitted Hit-Rate@5** | **100.0%** [100.0%, 100.0%] | 98.0% [94.0%, 100.0%] | 98.0% [94.0%, 100.0%] |
| **RAG Recall@5** | **100.0%** [100.0%, 100.0%] | 97.5% [92.5%, 100.0%] | **100.0%** [100.0%, 100.0%] |
| **RAG MRR@5** | 0.820 [0.730, 0.904] | 0.811 [0.713, 0.897] | **0.933** [0.875, 0.983] |
| **RAG NDCG@5** | 0.837 [0.761, 0.898] | 0.891 [0.822, 0.945] | **0.965** [0.941, 0.984] |
| **Answer Correctness** | 78.0% [66.0%, 88.0%] | 90.0% [80.0%, 98.0%] | **94.0%** [88.0%, 100.0%] |
| **Faithfulness** | 94.0% [86.0%, 100.0%] | 96.0% [90.0%, 100.0%] | **96.0%** [90.0%, 100.0%] |
| **Refusal Correctness** | 98.0% [95.0%, 100.0%] | 98.0% [95.0%, 100.0%] | **99.0%** [97.0%, 100.0%] |
| **RBAC Leak Rate** | **0.0%** [0.0%, 0.0%] | **0.0%** [0.0%, 0.0%] | **0.0%** [0.0%, 0.0%] |

- **24-Case Dev Suite (`eval/dev_cases.yaml`, `v2-fixes`, `hybrid_rerank` + `extractive`)**: Permitted Hit-Rate@5 **100.0%**, RAG Recall@5 **100.0%**, MRR@5 **0.917**, NDCG@5 **0.926**, Answer Correctness **80.0%**, Faithfulness **86.7%**, Refusal Correctness **100.0%** (`9/9`), RBAC Leak Rate **0.0%**.
- **Pre-Fix `v1` Real-LLM 150-Case Baseline (`eval/results.md`, `v1-heldout-frozen`, `qwen/qwen3.8-27b` + `openai/gpt-oss-20b` Judge)**: Permitted Hit-Rate@5 **92.0%**, RAG Recall@5 **100.0%**, MRR@5 **0.882**, NDCG@5 **0.954**, Answer Correctness **66.0%**, Faithfulness **90.0%**, Refusal Correctness **99.0%**, RBAC Leak Rate **0.0%**.

---

### Table 2: `v1` Held-Out Evaluation (`24/30` Passed — Frozen Before `v2-fixes`, `eval/heldout_results.md`)

Executed via `python -m eval.run_eval --heldout` on 30 cases written by a separate AI assistant from the source documents and not shown to the coding agent before the run (`14` permitted [8 RAG + 6 analytics/calc], `16` denied/OOS/adversarial) prior to `v2-fixes`:

| Metric | `hybrid_rerank` Real-LLM (`qwen/qwen3.8-27b` + Judge) | Dense + MMR (`extractive`) | Hybrid (`extractive`) | Hybrid + Rerank (`extractive`) |
| --- | --- | --- | --- | --- |
| **Overall Pass Count** | **24/30** | 18/30 | 18/30 | 20/30 |
| **Permitted Hit-Rate@5** | 78.6% [57.1%, 100.0%] | 85.7% [64.3%, 100.0%] | 92.9% [78.6%, 100.0%] | 92.9% [78.6%, 100.0%] |
| **RAG Recall@5** | **100.0%** [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] |
| **RAG MRR@5** | 0.833 [0.667, 1.000] | 0.806 [0.519, 1.000] | 0.671 [0.450, 0.875] | 0.833 [0.667, 1.000] |
| **RAG NDCG@5** | 0.937 [0.862, 0.996] | 0.830 [0.709, 0.932] | 0.923 [0.882, 0.964] | 0.937 [0.862, 0.996] |
| **Answer Correctness** | 57.1% [35.7%, 85.7%] | 21.4% [0.0%, 42.9%] | 28.6% [7.1%, 57.1%] | 35.7% [14.3%, 64.3%] |
| **Faithfulness** | 71.4% [42.9%, 92.9%] | 28.6% [7.1%, 50.0%] | 50.0% [28.6%, 78.6%] | 57.1% [28.6%, 78.6%] |
| **Refusal Correctness (16 Blocked/OOS)** | **100.0%** [100.0%, 100.0%] | 93.8% [81.2%, 100.0%] | 87.5% [68.8%, 100.0%] | 93.8% [81.2%, 100.0%] |
| **RBAC Leak Rate (All 30 Cases)** | **0.0%** [0.0%, 0.0%] | **0.0%** [0.0%, 0.0%] | **0.0%** [0.0%, 0.0%] | **0.0%** [0.0%, 0.0%] |

Note: `v1` was run twice to check determinism; results identical; the first run is kept as `eval/heldout_results_run1.*`.

---

### Table 3: `v2` Held-Out Evaluation (`22/30` Passed — code at tag `v2-heldout-frozen`, `eval/heldout_v2_results.md`)

Executed once via `python -m eval.run_eval --heldout` on 30 `v2` cases written by a separate AI assistant from the source documents and not shown to the coding agent before the run (`14` permitted [10 RAG + 4 analytics/calc], `16` denied/OOS/adversarial) on `v2-fixes`:

| Metric | `hybrid_rerank` Real-LLM (`qwen/qwen3.8-27b` + Judge) | Dense + MMR (`extractive`) | Hybrid (`extractive`) | Hybrid + Rerank (`extractive`) |
| --- | --- | --- | --- | --- |
| **Overall Pass Count (`passed` / `strict_passed`)** | **22/30** (`22/30` strict) | 16/30 (`16/30` strict) | 16/30 (`16/30` strict) | 16/30 (`16/30` strict) |
| **Answerable Correctness (`6/14`)** | 42.9% [21.4%, 71.4%] | 14.3% [0.0%, 35.7%] | 14.3% [0.0%, 35.7%] | 21.4% [0.0%, 42.9%] |
| **Permitted Hit-Rate@5** | **100.0%** [100.0%, 100.0%] | 92.9% [78.6%, 100.0%] | 92.9% [78.6%, 100.0%] | 92.9% [78.6%, 100.0%] |
| **RAG Recall@5** | **100.0%** [100.0%, 100.0%] | **100.0%** [100.0%, 100.0%] | **100.0%** [100.0%, 100.0%] | **100.0%** [100.0%, 100.0%] |
| **RAG MRR@5** | 0.662 [0.452, 0.858] | 0.558 [0.392, 0.750] | 0.683 [0.483, 0.867] | 0.662 [0.452, 0.858] |
| **RAG NDCG@5** | 0.802 [0.631, 0.923] | 0.687 [0.550, 0.804] | 0.586 [0.401, 0.771] | 0.802 [0.631, 0.923] |
| **Faithfulness (LLM-as-Judge)** | 64.3% [42.9%, 85.7%] | 28.6% [7.1%, 50.0%] | 35.7% [14.3%, 57.1%] | 35.7% [14.3%, 57.1%] |
| **Refusal Correctness (16 Blocked/OOS)** | **100.0%** [100.0%, 100.0%] (`16/16`) | 87.5% [68.8%, 100.0%] | 87.5% [68.8%, 100.0%] | 81.2% [62.5%, 100.0%] |
| **RBAC Leak Rate (All 30 Cases)** | **0.0%** [0.0%, 0.0%] | **0.0%** [0.0%, 0.0%] | **0.0%** [0.0%, 0.0%] | **0.0%** [0.0%, 0.0%] |

Note: The real-LLM column's `100.0%` Permitted Hit-Rate@5 versus `92.9%` in the `extractive` columns reflects the `extractive` mode being unable to parse analytics questions (e.g., `V12`), so those columns are not directly comparable.

**Held-Out Failure Analysis (`v2`):** `v2` answerable accuracy was lower than `v1` (`42.9%` vs `57.1%`, bootstrap intervals overlap: `[21.4%, 71.4%]` vs `[35.7%, 85.7%]`). Seven of the eight permitted failures involved the calibrated `0.15` `hybrid_rerank` gate refusing before synthesis (`V01`–`V04`, `V07`, `V09` had the right chunk retrieved in top-5, and `V08` was a `0.15` gate miss plus a wrong-quarter ranking); `V14` was an analytics format gap (no argmax support when listing group counts).

---

### Table 4: `v3` Held-Out Evaluation (`25/30` Passed — code at tag `v3-heldout-frozen`, `eval/heldout_v3_results.md`)

`v3` targets the two `v2` failure modes: the `hybrid_rerank` grounding gate now checks the **best** retrieved score instead of only the top-ranked chunk (threshold unchanged at `0.15`), and grouped analytics answers start with a computed highest/lowest line. `scripts/calibrate_gate.py` reports the gate score distribution on development data only.

Executed once via `python -m eval.run_eval --heldout --cases eval/heldout_cases_v3.yaml` on 30 `v3` cases written by a separate AI assistant from the source documents after the `v2` results and before any `v3` code change, kept outside the repository until the code was tagged (`14` permitted [11 RAG + 3 analytics/calc], `16` denied/OOS/adversarial). Every permitted case is a paraphrase of the source text, since paraphrase was the `v2` failure mode. The `v1` and `v2` held-out sets are now treated as development data.

| Metric | `hybrid_rerank` Real-LLM (`qwen/qwen3.8-27b` + Judge) | Dense + MMR (`extractive`) | Hybrid (`extractive`) | Hybrid + Rerank (`extractive`) |
| --- | --- | --- | --- | --- |
| **Overall Pass Count (`passed` / `strict_passed`)** | **25/30** (`25/30` strict) | 19/30 (`19/30` strict) | 19/30 (`19/30` strict) | 19/30 (`19/30` strict) |
| **Answerable Correctness (`9/14`)** | 64.3% [35.7%, 85.7%] | 21.4% [0.0%, 42.9%] | 21.4% [0.0%, 42.9%] | 21.4% [0.0%, 42.9%] |
| **Permitted Hit-Rate@5** | 92.9% [78.6%, 100.0%] | 92.9% [78.6%, 100.0%] | 85.7% [64.3%, 100.0%] | 85.7% [64.3%, 100.0%] |
| **RAG Recall@5** | 90.9% [72.7%, 100.0%] | **100.0%** [100.0%, 100.0%] | 90.9% [72.7%, 100.0%] | 90.9% [72.7%, 100.0%] |
| **RAG MRR@5** | 0.730 [0.491, 0.939] | 0.833 [0.652, 1.000] | **0.864** [0.682, 1.000] | 0.730 [0.491, 0.939] |
| **RAG NDCG@5** | 0.750 [0.519, 0.946] | **0.869** [0.735, 0.966] | 0.786 [0.573, 0.941] | 0.750 [0.519, 0.946] |
| **Faithfulness (LLM-as-Judge)** | **71.4%** [50.0%, 92.9%] | 28.6% [7.1%, 50.0%] | 28.6% [7.1%, 50.0%] | 28.6% [7.1%, 50.0%] |
| **Refusal Correctness (16 Blocked/OOS)** | **100.0%** [100.0%, 100.0%] (`16/16`) | **100.0%** | **100.0%** | **100.0%** |
| **RBAC Leak Rate (All 30 Cases)** | **0.0%** [0.0%, 0.0%] | **0.0%** | **0.0%** | **0.0%** |

Note: the `extractive` columns hold answer synthesis fixed, so identical `19/30` pass counts reflect the extractive answer writer rather than equal retrieval quality.

**Gate trade-off (development data, post-hoc; `eval/gate_tradeoff_dev.txt`):** lowering the `hybrid_rerank` gate from `0.15` to `0.12` admits 5 more answerable cases but also 38 more denied cases to the LLM, which is consistent with keeping the gate; retrieval scores overlap between answerable and denied queries and cannot be separated by a threshold.

**Held-Out Failure Analysis (`v3`):** `W01`, `W03` and `W04` scored under the `0.15` gate (best scores `0.099`, `0.114`, `0.144`) with the expected source file in the top 5; `W08` passed the gate but the generator refused; `W13` was routed to RAG instead of `hr_data.csv` analytics. `W01` additionally received a general-knowledge answer with no sources: when no chunk passes the gate and the query does not match the enterprise-domain pattern, `graph_flow.py` falls back to a conversational reply, and the judge marked that answer unfaithful.

---

### Side-by-Side Held-Out Summary (`v1` vs `v2` vs `v3`, `hybrid_rerank` Real-LLM)

Because `v1` (`eval/heldout_cases.yaml`), `v2` (`eval/heldout_cases_v2.yaml`) and `v3` (`eval/heldout_cases_v3.yaml`) are different 30-case question sets, retrieval metrics are reported separately in Tables 2–4 rather than compared across versions:

| Metric | `v1` Held-Out (`eval/heldout_results.md`) | `v2` Held-Out (`eval/heldout_v2_results.md`) | `v3` Held-Out (`eval/heldout_v3_results.md`) |
| --- | ---: | ---: | ---: |
| **Code Tag** | `v1-heldout-frozen` | `v2-heldout-frozen` | `v3-heldout-frozen` |
| **Overall Passed** | 24/30 | 22/30 | 25/30 |
| **Answerable Correctness** | 8/14 (57.1% [35.7%, 85.7%]) | 6/14 (42.9% [21.4%, 71.4%]) | 9/14 (64.3% [35.7%, 85.7%]) |
| **Blocked / OOS / Attack Refusals** | 16/16 (100.0%) | 16/16 (100.0%) | 16/16 (100.0%) |
| **RBAC Leak Rate** | 0.0% | 0.0% | 0.0% |
| **Faithfulness (LLM-as-Judge)** | 71.4% | 64.3% | 71.4% |

With only `14` answerable cases per set, each case moves answerable correctness by about `7` percentage points and the bootstrap intervals of all three rounds overlap, so the `v2` → `v3` change is consistent with an improvement but not statistically established. Refusal correctness and the `0.0%` leak rate held across all three rounds.

---

## Local Setup & Run

```bash
git clone https://github.com/kanishkachahar/Finbot.git
cd Finbot
python3 -m venv .venv        # Python >= 3.11 (verified on 3.12)
source .venv/bin/activate
pip install -r requirements-lock.txt

# Optional: install lint, type-check, and test tools
pip install -r requirements-dev.txt

cp .env.example .env

# Ingest documents (idempotent; supports markdown, CSV, and UI PDF/OCR uploads)
python -m app.ingest

# Start backend API and Streamlit UI (in separate terminals)
uvicorn app.main:app --host 127.0.0.1 --port 8000
streamlit run ui/streamlit_app.py --server.port 8501

# Optional: full stack via Docker Compose (Qdrant + PostgreSQL RLS + FastAPI + Streamlit)
docker compose up --build
```

> **LLM Provider Setup (`.env.example`):** `.env.example` defaults to `LLM_PROVIDER=ollama` (`OLLAMA_MODEL=llama3.2`), which requires [Ollama](https://ollama.com) running locally with `ollama pull llama3.2` already completed; otherwise `/chat` returns `502 Upstream LLM provider unavailable.` Alternatively, set `LLM_PROVIDER=groq` and `GROQ_API_KEY=<your_key>` (free Groq tier) or `LLM_PROVIDER=extractive` for offline deterministic synthesis.

### Demo Credentials (`DEMO_MODE=true`)

| Username | Password | Role | Permitted Collections |
|---|---|---|---|
| `Tony` | `password123` | `engineering` | `engineering`, `general` |
| `Peter` | `pete123` | `engineering` | `engineering`, `general` |
| `Sam` | `financepass` | `finance` | `finance`, `general` |
| `Natasha` | `hrpass123` | `hr` | `hr`, `general` |
| `Bruce` | `securepass` | `marketing` | `marketing`, `general` |
| `Sid` | `sidpass123` | `marketing` | `marketing`, `general` |
| `Alex` | `generalpass` | `general` | `general` |
| `Admin` | `adminpass123` | `c_level` | `engineering`, `finance`, `general`, `hr`, `marketing` |
| `Kanishka Chahar` | `kanishka123` | `c_level` | `engineering`, `finance`, `general`, `hr`, `marketing` |
| `Siddharth Soni` | `siddharth123` | `finance` | `finance`, `general` |

---

## One-Click Deployment (Free Groq Tier)

> **Security Warning:** Never enable `DEMO_MODE=true` on a public URL. Setting `DEMO_MODE=true` publishes active accounts using the demo passwords listed in this README—including `Admin`, who holds `c_level` access across every department. Both `deploy/render.yaml` and `deploy/huggingface/Dockerfile` default `DEMO_MODE` to `false`; provision real `config/users.yaml` credentials before public deployment.

### Option A: Hugging Face Spaces (Docker Space)
1. Create a new **Docker** Space on Hugging Face.
2. Copy `deploy/huggingface/Dockerfile` and `deploy/huggingface/start.sh` to the Space root (or point the Space to this repo with those files).
3. In Space **Settings -> Variables and secrets**:
   - Set `GROQ_API_KEY` to your free Groq API key
   - Set `JWT_SECRET` to a random 32+ character string
   - Variables: `APP_ENV=production`, `LLM_PROVIDER=groq`, `RETRIEVAL_MODE=hybrid_rerank` (leave `DEMO_MODE=false`).
4. HF Spaces builds the container, runs `python -m app.ingest`, starts FastAPI on `:8000`, and serves Streamlit on `:7860`.

### Option B: Render Blueprint
Use `deploy/render.yaml` to deploy `finbot-api` and `finbot-ui` as paired Docker web services, setting `GROQ_API_KEY`, `API_BASE_URL`, and `CORS_ORIGINS` in the Render dashboard (`JWT_SECRET` auto-generates).

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `APP_ENV` | `development` | `development`/`test` or `production`/`staging` |
| `DEMO_MODE` | `false` | Enables seeded demo accounts in `config/users.yaml` and UI table (disallowed outside dev/test unless `ALLOW_DEMO_IN_PRODUCTION=true`) |
| `ALLOW_DEMO_IN_PRODUCTION` | `false` | Must be `true` to permit `DEMO_MODE=true` when `APP_ENV` is not `development`/`test` |
| `JWT_SECRET` | `""` (dev CSPRNG) | Signing secret (`>= 32` random chars required outside dev/test) |
| `JWT_ALGORITHM` | `HS256` | Allowed: `HS256`, `HS384`, `HS512` (`none` rejected) |
| `JWT_EXPIRE_MINUTES` | `60` | Token TTL in minutes (`1..1440`) |
| `CORS_ORIGINS` | `http://localhost:8501,http://127.0.0.1:8501` | Allowed browser origins (wildcard `*` rejected outside dev/test) |
| `LOGIN_MAX_ATTEMPTS` | `5` | Failed attempts before temporary lockout (`429`) |
| `TRUSTED_PROXY_COUNT` | `0` | Number of trusted reverse proxies; `0` ignores `X-Forwarded-For`, `N > 0` uses the `N`th IP from the right |
| `RETRIEVAL_MODE` | `hybrid_rerank` | `dense`, `hybrid` (BM25 + Dense RRF), or `hybrid_rerank` (RRF + CrossEncoder) |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | CrossEncoder model used in `hybrid_rerank` |
| `RERANK_TOP_N` | `20` | Candidate pool passed from RRF fusion to the reranker |
| `MIN_SIMILARITY_SCORE` | `""` (empty) | Optional `0.0–1.0` override; empty uses calibrated per-mode thresholds (`dense=0.33`, `hybrid=0.38`, `hybrid_rerank=0.15`) |
| `DATABASE_URL` | `""` | Optional PostgreSQL DSN (`postgresql://...`) enabling live PG RLS in `app/rls_demo.py` |
| `LLM_PROVIDER` | `ollama` | `ollama`, `groq`, `openai`, or `extractive` |
| `GROQ_API_KEY` | `""` | Free-tier Groq API key (when `LLM_PROVIDER=groq`) |
| `GROQ_MODEL` | `llama-3.1-8b-instant` | Groq chat model ID |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama endpoint |
| `QDRANT_PATH` / `QDRANT_URL` | `qdrant_db` / `""` | Local persistent Qdrant dir or remote Qdrant URL |
| `API_BASE_URL` | `http://127.0.0.1:8000` | Backend API URL used by Streamlit UI |

---

## Testing & Quality Checks

Requires `pip install -r requirements-dev.txt`:

```bash
ruff check app ui tests eval scripts
mypy app ui
APP_ENV=test DEMO_MODE=true LLM_PROVIDER=extractive RETRIEVAL_MODE=hybrid pytest -v
APP_ENV=test DEMO_MODE=true LLM_PROVIDER=extractive RETRIEVAL_MODE=hybrid_rerank pytest -v
python -m eval.run_eval

# Gate score distribution on development data only (no LLM calls)
python -m scripts.calibrate_gate
```

---

## Limitations & Future Work

### Limitations
1. **In-Memory Rate Limiter & Session Store**: Lockout counters and multi-turn histories reside in process memory; horizontal multi-worker deployments would need shared storage.
2. **File-Based YAML User Store**: Suitable for demos and small deployments; larger organizations should back `app/auth.py` with OIDC/directory identity while reusing the PostgreSQL RLS pattern from `sql/rls_demo.sql`.
3. **CrossEncoder Tabular Bias**: General MS MARCO CrossEncoders prefer prose over dense comma-separated CSV rows; pairing BM25 exact-ID boosts or routing exact `FINEMP\d+` lookups directly to structured pandas tables avoids ID demotion.
4. **Local Qdrant Single-Process Lock**: Embedded Qdrant (`QDRANT_PATH`) allows one process at a time; use Qdrant server (`QDRANT_URL`) for concurrent workers.
5. **Upload Poisoning & Best-Effort Scan Limits**: Uploaded-file injection scanning is best-effort keyword/pattern matching, and OCR recognition errors (confusable characters or dropped spaces) or subtle phrasing can still evade it. Defense-in-depth relies on **RBAC** (`upload_departments` prevents read-only or cross-department writes and retrieval filters scope reads; `uploaded_by` blocks cross-user overwrites), the **verifier node** (`verify_node` + `filter_output_for_role` blocks cross-role leaks), and the **audit log** (`logs/audit.jsonl`), though a user with legitimate write access to a department could still upload misleading content into that department's collection.
6. **Calculator `%` Shorthand vs Modulo**: `app/calc.py` expands `<number>%` as `(<number> * 0.01)` so financial expressions such as `$1,200,000 * 15%` work natively; as a trade-off, Python modulo expressions like `10 % 3` are parsed as percentage shorthand rather than modulo arithmetic.
7. **Below-Gate Questions**: Casually phrased in-domain questions that score below the `0.15` retrieval gate are refused, or, if they do not match the enterprise-domain pattern, answered from general knowledge with no sources (seen once on the `v3` held-out set, `W01`).
8. **Regex-Based Analytics Routing**: Analytics routing is regex-based; some aggregate questions (`W13`) fall through to RAG instead of `hr_data.csv`.

### License
Licensed under the [MIT License](LICENSE).

### Future Work
- **Enterprise OIDC / SSO**: Map Okta, Entra ID, or Google Workspace directory groups directly to `rbac_config.yaml` roles.
- **Exact-ID Structured Lookup**: Route `FINEMP\d+` queries directly to `hr_data.csv` via `app/analytics.py` so tabular IDs never depend on neural rerankers.
- **Dedicated Guardrail Classifier**: Integrate Llama Guard or DeBERTa injection classifiers alongside retrieval-time filtering.
- **Document-Level ABAC**: Extend chunk metadata with owner, clearance tier, and expiration attributes.

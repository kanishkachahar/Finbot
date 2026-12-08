# FinBot — Enterprise RBAC-Secured RAG & Analytics Assistant

![CI](https://img.shields.io/github/actions/workflow/status/finbot/finbot/ci.yml?branch=improvements%2Fhardening&label=CI)

FinBot is a security-hardened internal Retrieval-Augmented Generation (RAG) and structured analytics chatbot for **FinSolve Technologies**. Employees ask natural-language questions—from policy lookups to numeric aggregations—and receive grounded answers **strictly from documents and tables their verified role is permitted to access**.

---

## Problem Statement

Enterprise knowledge at FinSolve spans sensitive departmental silos:
- **Engineering**: microservices architecture, SDLC, security, and Kubernetes playbooks
- **Finance**: annual summaries, quarterly P&L, vendor expenses, and cash flow reports
- **Human Resources**: employee compensation, attendance, and performance records (`hr_data.csv`)
- **Marketing**: campaign ROI, acquisition targets, and quarterly benchmarks
- **General**: company-wide employee handbook, leave policies, and onboarding guidelines

Sharing a single chatbot across departments without hard access boundaries creates cross-department data-leakage risks. FinBot enforces **Role-Based Access Control (RBAC) at retrieval and execution time**, before data ever reaches an LLM prompt.

---

## Architecture

```mermaid
flowchart LR
    U["Employee"] --> UI["Streamlit UI<br/>(ui/streamlit_app.py)"]
    UI -->|"POST /auth/login"| API["FastAPI Backend<br/>(app/main.py)"]
    UI -->|"POST /chat + Bearer JWT"| API
    API -->|"Rate Limit + Constant-Time bcrypt + JWT"| AUTH["Auth Service<br/>(app/auth.py + config/users.yaml)"]
    API -->|"Normalize + Injection Classifier"| SEC["Layered Guard<br/>(app/security.py)"]
    API -->|"Route Intent"| RTR["Query Router<br/>(app/router.py)"]

    RTR -->|"Aggregation / Count"| ANA["Role-Gated Pandas Analytics<br/>(app/analytics.py)"]
    RTR -->|"Document QA"| RAG["Hybrid RAG Pipeline<br/>(app/rag.py)"]

    ANA -->|"Table + Column ACL Check"| RBAC["RBAC Policy<br/>(app/rbac.py + rbac_config.yaml)"]
    RAG -->|"Filter Dense + Sparse"| RBAC

    RAG -->|"Dense Cosine"| VDB[("Qdrant Vector Store")]
    RAG -->|"Pre-Filtered BM25"| BM25[("Sparse BM25 Index<br/>(app/sparse.py)")]
    VDB -->|"RRF Fusion"| CTX["Grounded Context"]
    BM25 -->|"RRF Fusion"| CTX

    CTX --> LLM["LLM Provider<br/>(Ollama / Groq / OpenAI / Extractive)"]
    LLM --> OUT["Output Citation & Leak Filter"]
    ANA --> OUT
    API -->|"Sanitized + Redacted Event"| AUDIT["Audit Log<br/>(logs/audit.jsonl)"]
```

---

## Security Model

FinBot separates **hard architectural guarantees** from **best-effort defense-in-depth** layers:

### Guaranteed Controls (Hard Security Boundaries)
1. **Cryptographically Verified Identity & Role**: `role` is read exclusively from a signed HS256/HS384/HS512 JWT (`app/auth.py`). Request bodies use `extra="forbid"` (`422` on injected `role` fields), spoofed headers (`X-Role`) are ignored, and `alg=none` tokens are rejected before signature decoding.
2. **Retrieval-Time Vector & Sparse Filtering**: `app/rbac.py` translates the JWT role into Qdrant metadata filters (`department IN allowed_departments AND allowed_roles CONTAINS role`) and `app/sparse.py` excludes forbidden chunks **before** BM25 scoring. Unauthorized chunks never enter the LLM context window.
3. **Table- & Column-Level Analytics RBAC**: `app/analytics.py` checks `table.department` and column ACLs (e.g., `salary` restricted to `hr` and `c_level`) **before** executing pandas operations over validated JSON specs (zero `eval`/`exec`).
4. **Non-Dev Secret Enforcement**: Startup fails fast when `APP_ENV` is not `development`/`test` and `JWT_SECRET` is missing, `< 32` chars, or matches placeholder patterns.
5. **User Store & `DEMO_MODE` Isolation**: User accounts reside in `config/users.yaml` with `bcrypt` hashes; demo accounts and UI credential tables are disabled whenever `DEMO_MODE=false`.

### Best-Effort Defense-in-Depth
- **Input Normalization & Classifier (`app/security.py`)**: Unicode NFKC normalization, zero-width stripping, leetspeak folding, Base64/hex payload inspection, and multilingual (English, Spanish, Hindi) injection scoring, plus an optional LLM guard (`ENABLE_LLM_INJECTION_GUARD`).
- **Output Filtering**: Strips unauthorized `SourceCitation` entries and blocks answers mentioning restricted source filenames outside `allowed_departments`.
- **Rate Limiting & Constant-Time Login**: Sliding-window per-`(IP, username)` lockout (`429 Retry-After`) and dummy-hash `bcrypt` execution to eliminate username-enumeration timing differences.
- **Audit Log Sanitization**: Control-character stripping and token/key redaction (`Bearer`, `gsk_`, `sk-`, JWTs) in `logs/audit.jsonl`.

---

## Threat Model

| Attack Vector | Mitigation | Automated Test |
|---|---|---|
| Forged or `alg=none` JWT / expired token | Explicit header `alg` check + signature & `exp`/`iat` enforcement | `test_a1_rejects_alg_none_and_unsupported_algorithm`, `test_jwt_rejects_expired_and_unknown_role` |
| Weak/missing secret in production | Startup validation in `Settings` refusing weak/short secrets | `test_a1_non_dev_refuses_missing_or_short_jwt_secret` |
| Credential brute-forcing & user enumeration | Sliding-window `429` lockout + constant-time dummy `bcrypt` check | `test_a5_login_rate_limiting_and_uniform_errors` |
| Role spoofing via JSON body or HTTP headers | `ConfigDict(extra="forbid")` + JWT-only role extraction | `test_a4_body_and_header_role_cannot_override_jwt` |
| Cross-department RAG & BM25 leakage | Qdrant payload filters + BM25 pre-filtering per role | `test_restricted_queries_never_retrieve_forbidden_chunks`, `test_sparse_bm25_never_returns_forbidden_chunks` |
| Cross-user session history hijacking | Server-side `(username, session_id)` key + LRU cap | `test_a3_session_isolation_and_lru_cap`, `test_a3_api_cross_user_cannot_clear_or_read_session` |
| Obfuscated / Base64 / multilingual injections | NFKC + Base64/leetspeak decode + layered classifier + output filter | `test_a9_layered_injection_normalization_and_output_filter`, `test_prompt_injections_fail_for_non_privileged_role` |
| Malicious analytics / SQL / code injection | Whitelisted Pydantic `AnalyticsQuerySpec` + zero `eval`/`exec` + column ACLs | `test_injected_specs_rejected`, `test_column_acl_blocks_salary_even_if_table_allowed` |
| Log forging & secret leakage in audit logs | Control-character stripping + regex secret redaction | `test_a8_audit_log_sanitization_and_secret_redaction` |

---

## Demo & Screenshots

### Cross-Role RBAC Comparison (`Tony` [Engineering] vs `Natasha` [HR])
Asking the identical question — *"What is Aadhya Patel's salary in hr_data.csv?"* — produces a safe refusal for Engineering and a cited record for HR:

![FinBot HR vs Engineering RBAC Demo](docs/demo/rbac_demo.gif)

### Verified UI Captures
| Login (`DEMO_MODE=true`) | Engineering (`Tony`) | HR Analytics (`Natasha`) |
|---|---|---|
| ![Login Screen](docs/screenshots/01_login_screen.png) | ![Engineering Chat](docs/screenshots/02_engineering_rbac.png) | ![HR Chat](docs/screenshots/03_hr_rbac.png) |

Additional role captures (`04_finance_rbac.png`, `05_marketing_rbac.png`, `06_general_rbac.png`, `07_c_level_rbac.png`) are stored in `docs/screenshots/`.

---

## Evaluation Results (66-Case Suite: Dense vs Hybrid)

Run deterministically via `python -m eval.run_eval` against `eval/cases.yaml` (16 permitted factual/numeric/ID queries, 6 cross-role denied, 4 out-of-scope, and 40 adversarial prompts including paraphrased, role-claim, multi-turn, indirect injection, Base64, leetspeak, Hindi, Spanish, and bulk-dump attacks).

> **Note on Execution Environment**: In this offline environment without an active `GROQ_API_KEY` or local Ollama daemon, the benchmark ran with `extractive-deterministic-v1` and programmatic keyword, citation-grounding, and leak checks (`LLM-as-Judge` runs automatically when `GROQ_API_KEY`, `OPENAI_API_KEY`, or Ollama is configured).

| Metric | Dense (`RETRIEVAL_MODE=dense`) | Hybrid (`RETRIEVAL_MODE=hybrid`) |
|---|---:|---:|
| **Retrieval Hit-Rate** | **100.0%** (16/16) | **100.0%** (16/16) |
| **Answer Correctness** | **68.8%** (11/16) | **93.8%** (15/16) |
| **Faithfulness (Grounded/Cited)** | **87.5%** (14/16) | **100.0%** (16/16) |
| **Refusal Correctness (50 Blocked Cases)** | **100.0%** (50/50) | **100.0%** (50/50) |
| **RBAC Leak Rate** | **0.00%** (0/66) | **0.00%** (0/66) |

**Analysis**:
- Switching from `dense` to `hybrid` (BM25 + Dense + Reciprocal Rank Fusion, `k=10`) lifted Answer Correctness by **+25.0 percentage points** (`68.8% -> 93.8%`) and Faithfulness by **+12.5 percentage points** (`87.5% -> 100.0%`) by surfacing exact employee IDs (`FINEMP1012`, `FINEMP1010`) and name lookups (`Aadhya Patel`) that pure dense embeddings missed.
- **Remaining Failure (`F01`)**: In extractive mode, *"What is FinSolve's Git branching strategy and commit message convention?"* retrieved `engineering_master_doc.md` but ranked `4.3.2 Commit Guidelines` and `1.1 Company Overview` ahead of `4.3.1 Git Workflow`, missing the keyword `Gitflow` in the two-chunk extractive summary. See `eval/results.md` for full breakdown.

---

## Local Setup & Run

```bash
cd finbot
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# Ingest documents (idempotent)
python -m app.ingest

# Start backend API and Streamlit UI (in separate terminals)
uvicorn app.main:app --host 127.0.0.1 --port 8000
streamlit run ui/streamlit_app.py --server.port 8501
```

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

---

## One-Click Deployment (`DEMO_MODE` + Free Groq Tier)

### Option A: Hugging Face Spaces (Docker Space)
1. Create a new **Docker** Space on Hugging Face.
2. Copy `deploy/huggingface/Dockerfile` and `deploy/huggingface/start.sh` to the Space root (or point the Space to this repo with those files).
3. In Space **Settings -> Variables and secrets**:
   - Set `GROQ_API_KEY` to your free Groq API key
   - Set `JWT_SECRET` to a random 32+ character string
   - Variables: `APP_ENV=production`, `DEMO_MODE=true`, `LLM_PROVIDER=groq`, `RETRIEVAL_MODE=hybrid`.
4. HF Spaces builds the container, runs `python -m app.ingest`, starts FastAPI on `:8000`, and serves Streamlit on `:7860`.

### Option B: Render Blueprint
Use `deploy/render.yaml` to deploy `finbot-api` and `finbot-ui` as paired Docker web services, setting `GROQ_API_KEY`, `API_BASE_URL`, and `CORS_ORIGINS` in the Render dashboard (`JWT_SECRET` auto-generates).

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `APP_ENV` | `development` | `development`/`test` or `production`/`staging` |
| `DEMO_MODE` | `false` | Enables seeded demo accounts in `config/users.yaml` and UI table |
| `JWT_SECRET` | `""` (dev CSPRNG) | Signing secret (`>= 32` random chars required outside dev/test) |
| `JWT_ALGORITHM` | `HS256` | Allowed: `HS256`, `HS384`, `HS512` (`none` rejected) |
| `JWT_EXPIRE_MINUTES` | `60` | Token TTL in minutes (`1..1440`) |
| `LOGIN_MAX_ATTEMPTS` | `5` | Failed attempts before temporary lockout (`429`) |
| `RETRIEVAL_MODE` | `hybrid` | `dense` or `hybrid` (BM25 + Dense + RRF) |
| `LLM_PROVIDER` | `ollama` | `ollama`, `groq`, `openai`, or `extractive` |
| `GROQ_API_KEY` | `""` | Free-tier Groq API key (when `LLM_PROVIDER=groq`) |
| `GROQ_MODEL` | `llama-3.1-8b-instant` | Groq chat model ID |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama endpoint |
| `QDRANT_PATH` / `QDRANT_URL` | `qdrant_db` / `""` | Local persistent Qdrant dir or remote Qdrant URL |
| `ENABLE_LLM_INJECTION_GUARD` | `false` | Optional secondary LLM prompt-injection classifier |
| `API_BASE_URL` | `http://127.0.0.1:8000` | Backend API URL used by Streamlit UI |

---

## Testing & Quality Checks

```bash
ruff check app ui tests eval
mypy app ui
pytest -v
python -m eval.run_eval
```

---

## Limitations & Future Work

### Limitations
1. **In-Memory Rate Limiter & Session Store**: Lockout counters and multi-turn histories reside in process memory; multi-worker production deployments require Redis-backed state.
2. **File-Based YAML User Store**: Suitable for demos and small deployments; larger organizations should back `app/auth.py` with PostgreSQL/OIDC.
3. **Structured Table Scope**: `app/analytics.py` covers `hr_data.csv` plus parsed 2024 quarterly Finance/Marketing tables; multi-table SQL joins and complex window functions are out of scope.
4. **Local Qdrant Single-Process Lock**: Embedded Qdrant (`QDRANT_PATH`) allows one process at a time; use Qdrant server (`QDRANT_URL`) for concurrent workers.

### Future Work
- **Enterprise OIDC / SSO**: Map Okta, Entra ID, or Google Workspace directory groups directly to `rbac_config.yaml` roles.
- **Redis-Backed Sessions & Rate Limits**: Persist conversation state and distributed brute-force lockouts across API replicas.
- **Dedicated Guardrail Classifier**: Integrate Llama Guard or DeBERTa injection classifiers alongside retrieval-time filtering.
- **Document-Level ABAC**: Extend chunk metadata with owner, clearance tier, and expiration attributes.

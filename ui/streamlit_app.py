"""Streamlit frontend for FinBot RBAC-secured enterprise chatbot."""

from __future__ import annotations

import html
import os
import uuid
from typing import Any, Dict, List, Optional

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
DEMO_MODE_ENV = os.getenv("DEMO_MODE", "").strip().lower() == "true"

ROLE_COLORS = {
    "engineering": "#3B82F6",
    "finance": "#10B981",
    "hr": "#F59E0B",
    "marketing": "#8B5CF6",
    "general": "#64748B",
    "c_level": "#EF4444",
}

DEMO_ACCOUNTS = [
    ("Tony", "password123", "engineering"),
    ("Peter", "pete123", "engineering"),
    ("Sam", "financepass", "finance"),
    ("Natasha", "hrpass123", "hr"),
    ("Bruce", "securepass", "marketing"),
    ("Sid", "sidpass123", "marketing"),
    ("Alex", "generalpass", "general"),
    ("Admin", "adminpass123", "c_level"),
    ("Kanishka Chahar", "kanishka123", "c_level"),
    ("Siddharth Soni", "siddharth123", "finance"),
]

EXAMPLE_QUESTIONS: Dict[str, List[str]] = {
    "engineering": [
        "What is FinSolve's microservices architecture?",
        "What encryption do we use for data at rest and in transit?",
        "Which CI/CD tools does FinSolve use?",
        "How many days of annual leave do employees get?",
        "What is the statutory maternity leave entitlement?",
        "What is 15% of 1,200,000?",
    ],
    "finance": [
        "What was FinSolve's 2024 gross margin and net margin?",
        "What was FinSolve's total revenue in Q3 2024?",
        "What was FinSolve's net income in 2024?",
        "What is the statutory maternity leave entitlement?",
        "How many days of annual leave do employees get?",
        "What is 15% of 1,200,000?",
    ],
    "hr": [
        "What is Aadhya Patel's salary in hr_data.csv?",
        "How many employees work in the Finance department?",
        "What is the average performance rating of employees?",
        "How many employees are based in Mumbai?",
        "What is Aadhya Patel's role and department?",
        "How many days of annual leave do employees get?",
    ],
    "marketing": [
        "What was the InstantWire Global Expansion campaign ROI?",
        "How many new customers were acquired in Q1 2024?",
        "What were the key marketing campaigns in Q2 2024?",
        "How many days of annual leave do employees get?",
        "What is the statutory maternity leave entitlement?",
        "What is 15% of 1,200,000?",
    ],
    "general": [
        "What is the statutory maternity leave entitlement?",
        "How many days of annual leave do employees get?",
        "How many days a week can I work from home?",
        "On which day of the month is salary credited?",
        "How quickly should I report a salary discrepancy to HR?",
        "What is 15% of 1,200,000?",
    ],
    "c_level": [
        "What was FinSolve's 2024 gross margin and net margin?",
        "What was FinSolve's total revenue in Q3 2024?",
        "What is Aadhya Patel's salary in hr_data.csv?",
        "How many employees work in the Finance department?",
        "What is FinSolve's microservices architecture?",
        "What was the InstantWire Global Expansion campaign ROI?",
    ],
}

_SHIELD_SVG = (
    '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/></svg>'
)

_CSS = """
<style>
:root {
  --fb-bg: #0B1220;
  --fb-surface: #121B2E;
  --fb-surface-2: #172238;
  --fb-border: #24304A;
  --fb-text: #E6EBF5;
  --fb-muted: #8C98B0;
  --fb-accent: #4C8DFF;
  --fb-accent-2: #6EA4FF;
}
html, body, [class*="css"] {
  font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
}
/* Hide Streamlit chrome */
[data-testid="stToolbarActions"], .stAppDeployButton, [data-testid="stMainMenu"], footer { display: none !important; }
[data-testid="stHeader"] { background: transparent; }
/* Centered content column */
.block-container { max-width: 920px; padding-top: 1.5rem; padding-bottom: 6rem; }
[data-testid="stBottomBlockContainer"] { max-width: 920px; }

/* ---------- Header ---------- */
.fb-header {
  display: flex; align-items: center; justify-content: space-between;
  padding: 0.85rem 1.1rem; margin-bottom: 1.25rem;
  background: var(--fb-surface); border: 1px solid var(--fb-border); border-radius: 14px;
}
.fb-brand { display: flex; align-items: center; gap: 0.75rem; min-width: 0; }
.fb-brand > div:last-child { min-width: 0; }
.fb-logo { flex-shrink: 0; }
.fb-logo {
  width: 40px; height: 40px; border-radius: 11px; display: grid; place-items: center; color: #fff;
  background: linear-gradient(135deg, #4C8DFF 0%, #7B5CFF 100%);
  box-shadow: 0 6px 18px rgba(76, 141, 255, 0.28);
}
.fb-title { font-size: 1.15rem; font-weight: 700; color: var(--fb-text); line-height: 1.2; letter-spacing: -0.01em; }
.fb-sub { font-size: 0.8rem; color: var(--fb-muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.fb-user { display: flex; align-items: center; gap: 0.6rem; flex-shrink: 0; margin-left: 1rem; white-space: nowrap; }
.fb-username { font-size: 0.9rem; color: var(--fb-text); font-weight: 600; }
.fb-role {
  display: inline-flex; align-items: center; gap: 0.4rem;
  padding: 3px 10px; border-radius: 999px; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.05em;
  color: var(--role); background: color-mix(in srgb, var(--role) 16%, transparent);
  border: 1px solid color-mix(in srgb, var(--role) 45%, transparent);
}
.fb-role::before { content: ""; width: 6px; height: 6px; border-radius: 50%; background: var(--role); }

/* ---------- Chat bubbles: user right, assistant left ---------- */
[data-testid="stChatMessage"] { background: transparent !important; padding: 0.25rem 0; gap: 0.6rem; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { flex-direction: row-reverse; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
  flex: 0 1 auto; max-width: 75%; margin: 0 !important;
  background: linear-gradient(135deg, #2F6FE4 0%, #4C8DFF 100%); color: #fff;
  padding: 0.65rem 1rem; border-radius: 16px 16px 4px 16px;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] p { color: #fff; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] code {
  background: rgba(255, 255, 255, 0.18); color: #fff;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stChatMessageContent"] {
  flex: 0 1 auto; max-width: 85%; margin: 0 !important;
  background: var(--fb-surface); border: 1px solid var(--fb-border);
  padding: 0.75rem 1rem; border-radius: 16px 16px 16px 4px;
}
[data-testid="stChatMessageContent"] [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
[data-testid="stChatMessageContent"] p:last-child { margin-bottom: 0; }
[data-testid="stChatMessageAvatarUser"], [data-testid="stChatMessageAvatarAssistant"] {
  width: 34px; height: 34px; border-radius: 50%;
}
[data-testid="stChatMessageAvatarUser"] { background: #2F6FE4; color: #fff; }
[data-testid="stChatMessageAvatarAssistant"] { background: linear-gradient(135deg, #4C8DFF 0%, #7B5CFF 100%); color: #fff; }

/* Sources expander inside assistant bubble */
[data-testid="stChatMessageContent"] [data-testid="stExpander"] details {
  border: 1px solid var(--fb-border); border-radius: 10px; background: var(--fb-bg);
}
[data-testid="stChatMessageContent"] [data-testid="stExpander"] summary { font-size: 0.82rem; color: var(--fb-muted); }
.fb-src { display: flex; align-items: center; gap: 0.5rem; padding: 0.4rem 0; border-bottom: 1px solid var(--fb-border); font-size: 0.82rem; }
.fb-src:last-child { border-bottom: none; }
.fb-src-dept {
  padding: 1px 8px; border-radius: 6px; font-size: 0.7rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em;
  color: var(--role); background: color-mix(in srgb, var(--role) 15%, transparent);
}
.fb-src-file { color: var(--fb-text); font-weight: 600; }
.fb-src-sec { color: var(--fb-muted); flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.fb-src-score { color: var(--fb-muted); font-variant-numeric: tabular-nums; }

/* ---------- Empty state ---------- */
.fb-welcome { text-align: center; padding: 2.5rem 1rem 1.25rem; }
.fb-welcome h2 { font-size: 1.6rem; font-weight: 700; margin: 0 0 0.4rem; color: var(--fb-text); letter-spacing: -0.02em; }
.fb-welcome p { color: var(--fb-muted); margin: 0 auto; max-width: 560px; font-size: 0.95rem; }
.fb-try { color: var(--fb-muted); font-size: 0.78rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase; margin: 1.25rem 0 0.5rem; }
.st-key-examples [data-testid="stButton"] button {
  min-height: 64px; justify-content: flex-start; text-align: left; background: var(--fb-surface); border: 1px solid var(--fb-border);
  border-radius: 12px; padding: 0.7rem 1rem; color: var(--fb-text);
}
.st-key-examples [data-testid="stButton"] button > div { justify-content: flex-start; width: 100%; }
.st-key-examples [data-testid="stButton"] button p,
.st-key-examples [data-testid="stButton"] button div { text-align: left; white-space: normal !important; overflow: visible !important; text-overflow: clip !important; }
.st-key-examples [data-testid="stButton"] button:hover { border-color: var(--fb-accent); color: var(--fb-accent-2); }

/* ---------- Login ---------- */
.fb-login-brand { text-align: center; margin: 3rem 0 1.5rem; }
.fb-login-brand .fb-logo { width: 56px; height: 56px; border-radius: 16px; margin: 0 auto 1rem; }
.fb-login-brand h1 { font-size: 1.9rem; font-weight: 750; margin: 0; letter-spacing: -0.02em; color: var(--fb-text); padding: 0; }
.fb-login-brand p { color: var(--fb-muted); margin: 0.35rem 0 0; font-size: 0.95rem; }
.fb-pills { display: flex; justify-content: center; flex-wrap: wrap; gap: 0.5rem; margin-top: 1rem; }
.fb-pill { font-size: 0.75rem; color: var(--fb-muted); border: 1px solid var(--fb-border); border-radius: 999px; padding: 3px 10px; }
.st-key-demo_accounts table { width: 100%; font-size: 0.82rem; }
.st-key-demo_accounts table code { font-size: 0.78rem; }
[data-testid="stForm"] { background: var(--fb-surface); border: 1px solid var(--fb-border); border-radius: 16px; padding: 1.4rem 1.4rem 1rem; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] { background: #0E1628; border-right: 1px solid var(--fb-border); }
.fb-profile { display: flex; align-items: center; gap: 0.75rem; padding: 0.75rem; border: 1px solid var(--fb-border); border-radius: 12px; background: var(--fb-surface); }
.fb-avatar {
  width: 40px; height: 40px; border-radius: 50%; display: grid; place-items: center; font-weight: 700; color: #fff;
  background: var(--role);
}
.fb-profile-name { font-weight: 650; color: var(--fb-text); margin-bottom: 0.2rem; }
.fb-side-label { font-size: 0.72rem; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; color: var(--fb-muted); margin: 1.1rem 0 0.45rem; }
.fb-chips { display: flex; flex-wrap: wrap; gap: 0.35rem; }
.fb-chip { font-size: 0.75rem; padding: 2px 9px; border-radius: 6px; background: var(--fb-surface-2); border: 1px solid var(--fb-border); color: var(--fb-text); }
.fb-doc { font-size: 0.78rem; color: var(--fb-muted); padding: 0.2rem 0; }
</style>
"""


def _is_demo_mode() -> bool:
    if DEMO_MODE_ENV:
        return True
    try:
        with httpx.Client(timeout=3.0) as client:
            resp = client.get(f"{API_BASE_URL}/health")
            if resp.status_code == 200:
                return bool(resp.json().get("demo_mode", False))
    except httpx.HTTPError:
        pass
    return False


def _init_state() -> None:
    defaults: Dict[str, Any] = {
        "token": None,
        "username": None,
        "role": None,
        "allowed_departments": [],
        "upload_departments": [],
        "session_id": str(uuid.uuid4()),
        "messages": [],
        "top_k": 5,
        "uploaded_docs": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _login(username: str, password: str) -> Optional[str]:
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.post(
                f"{API_BASE_URL}/auth/login",
                json={"username": username, "password": password},
            )
            if resp.status_code == 401:
                return "Invalid username or password."
            resp.raise_for_status()
            token_data = resp.json()

            headers = {"Authorization": f"Bearer {token_data['access_token']}"}
            me_resp = client.get(f"{API_BASE_URL}/me", headers=headers)
            me_resp.raise_for_status()
            me_data = me_resp.json()

            uploads_data: List[Dict[str, Any]] = []
            try:
                up_resp = client.get(f"{API_BASE_URL}/documents/uploads", headers=headers)
                if up_resp.status_code == 200:
                    uploads_data = up_resp.json()
            except httpx.HTTPError:
                pass

            upload_depts: List[str] = []
            try:
                perm_resp = client.get(f"{API_BASE_URL}/documents/upload-permissions", headers=headers)
                if perm_resp.status_code == 200:
                    upload_depts = list(perm_resp.json().get("upload_departments", []))
            except httpx.HTTPError:
                pass

        st.session_state.token = token_data["access_token"]
        st.session_state.username = me_data["username"]
        st.session_state.role = me_data["role"]
        st.session_state.allowed_departments = me_data["allowed_departments"]
        st.session_state.upload_departments = upload_depts
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.session_state.uploaded_docs = uploads_data
        return None
    except httpx.ConnectError:
        return f"Unable to reach FinBot API at {API_BASE_URL}. Ensure the backend server is running."
    except httpx.HTTPError as exc:
        return f"Login failed: {exc}"


def _send_chat(message: str, top_k: int) -> Dict[str, Any]:
    headers = {"Authorization": f"Bearer {st.session_state.token}"}
    payload = {
        "message": message,
        "session_id": st.session_state.session_id,
        "top_k": top_k,
    }
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(f"{API_BASE_URL}/chat", json=payload, headers=headers)
        if resp.status_code == 401:
            raise PermissionError("Your session has expired. Please log in again.")
        if resp.status_code >= 500:
            detail = resp.json().get("detail", resp.text) if resp.headers.get("content-type", "").startswith("application/json") else resp.text
            raise RuntimeError(detail)
        resp.raise_for_status()
        return resp.json()


def _upload_document(filename: str, content: bytes, content_type: str, department: str) -> Dict[str, Any]:
    headers = {"Authorization": f"Bearer {st.session_state.token}"}
    files = {"file": (filename, content, content_type or "application/octet-stream")}
    data = {"department": department}
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(f"{API_BASE_URL}/documents/upload", files=files, data=data, headers=headers)
        if resp.status_code == 401:
            raise PermissionError("Your session has expired. Please log in again.")
        if resp.status_code >= 400:
            detail = (
                resp.json().get("detail", resp.text)
                if resp.headers.get("content-type", "").startswith("application/json")
                else resp.text
            )
            raise RuntimeError(detail)
        result = resp.json()
        try:
            up_resp = client.get(f"{API_BASE_URL}/documents/uploads", headers=headers)
            if up_resp.status_code == 200:
                st.session_state.uploaded_docs = up_resp.json()
        except httpx.HTTPError:
            pass
        return result


def _clear_chat() -> None:
    if st.session_state.token:
        try:
            headers = {"Authorization": f"Bearer {st.session_state.token}"}
            with httpx.Client(timeout=10.0) as client:
                client.post(
                    f"{API_BASE_URL}/chat/clear",
                    params={"session_id": st.session_state.session_id},
                    headers=headers,
                )
        except httpx.HTTPError:
            pass
    st.session_state.messages = []
    st.session_state.session_id = str(uuid.uuid4())


def _logout() -> None:
    _clear_chat()
    st.session_state.token = None
    st.session_state.username = None
    st.session_state.role = None
    st.session_state.allowed_departments = []
    st.session_state.upload_departments = []
    st.session_state.uploaded_docs = []


def _role_color(role: str) -> str:
    return ROLE_COLORS.get(role, "#64748B")


def _role_chip_html(role: str) -> str:
    return f'<span class="fb-role" style="--role:{_role_color(role)}">ROLE: {html.escape(role.upper())}</span>'


def _render_header() -> None:
    role = st.session_state.role or "general"
    username = html.escape(str(st.session_state.username or ""))
    st.markdown(
        f"""
        <div class="fb-header">
          <div class="fb-brand">
            <div class="fb-logo">{_SHIELD_SVG}</div>
            <div>
              <div class="fb-title">FinBot</div>
              <div class="fb-sub">Secure enterprise assistant · FinSolve Technologies</div>
            </div>
          </div>
          <div class="fb-user"><span class="fb-username">{username}</span>{_role_chip_html(role)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sources(sources: List[Dict[str, Any]]) -> None:
    with st.expander(f"Sources ({len(sources)})"):
        rows = []
        for src in sources:
            dept = str(src.get("department", ""))
            rows.append(
                f'<div class="fb-src">'
                f'<span class="fb-src-dept" style="--role:{_role_color(dept)}">{html.escape(dept)}</span>'
                f'<span class="fb-src-file">{html.escape(str(src.get("source_file", "")))}</span>'
                f'<span class="fb-src-sec">{html.escape(str(src.get("section", "")))}</span>'
                f'<span class="fb-src-score">{float(src.get("score", 0.0)):.3f}</span>'
                f"</div>"
            )
        st.markdown("".join(rows), unsafe_allow_html=True)


def _render_login_page() -> None:
    _, col_mid, _ = st.columns([1, 2, 1])
    with col_mid:
        st.markdown(
            f"""
            <div class="fb-login-brand">
              <div class="fb-logo">{_SHIELD_SVG}</div>
              <h1>FinBot</h1>
              <p>Secure enterprise assistant for FinSolve Technologies</p>
              <div class="fb-pills">
                <span class="fb-pill">Role-based access</span>
                <span class="fb-pill">Cited answers</span>
                <span class="fb-pill">Audit-logged</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.form("login_form", clear_on_submit=False):
            username = st.text_input("Username", placeholder="e.g. Tony")
            password = st.text_input("Password", type="password", placeholder="Enter password")
            submitted = st.form_submit_button("Sign in", use_container_width=True, type="primary")

        if submitted:
            if not username.strip() or not password:
                st.warning("Please enter both username and password.")
            else:
                err = _login(username.strip(), password)
                if err:
                    st.error(err)
                else:
                    st.rerun()

        if _is_demo_mode():
            with st.container(key="demo_accounts"), st.expander("Demo accounts"):
                st.markdown(
                    "| Username | Password | Role |\n|---|---|---|\n"
                    + "\n".join(f"| `{u}` | `{p}` | `{r}` |" for u, p, r in DEMO_ACCOUNTS)
                )


def _render_sidebar() -> Optional[str]:
    role = st.session_state.role or "general"
    username = str(st.session_state.username or "")
    with st.sidebar:
        st.markdown(
            f"""
            <div class="fb-profile">
              <div class="fb-avatar" style="--role:{_role_color(role)}">{html.escape(username[:1].upper())}</div>
              <div>
                <div class="fb-profile-name">{html.escape(username)}</div>
                {_role_chip_html(role)}
              </div>
            </div>
            <div class="fb-side-label">Can read</div>
            <div class="fb-chips">{"".join(f'<span class="fb-chip">{html.escape(d)}</span>' for d in st.session_state.allowed_departments)}</div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="fb-side-label">Uploads</div>', unsafe_allow_html=True)
        upload_depts = st.session_state.upload_departments
        target_dept: Optional[str] = None
        if upload_depts:
            target_dept = st.selectbox("Upload department", options=upload_depts, key="upload_dept")
        else:
            st.caption("Read-only for your role.")
        if st.session_state.uploaded_docs:
            for doc in st.session_state.uploaded_docs:
                owner = f" · {doc['uploaded_by']}" if doc.get("uploaded_by") else ""
                st.markdown(
                    f'<div class="fb-doc">{html.escape(doc["department"])}/{html.escape(doc["filename"])}'
                    f"{html.escape(owner)} · {doc['chunks']} chunks</div>",
                    unsafe_allow_html=True,
                )

        st.markdown('<div class="fb-side-label">Retrieval</div>', unsafe_allow_html=True)
        st.session_state.top_k = st.slider(
            "Chunks retrieved (top-k)", min_value=1, max_value=10, value=st.session_state.top_k
        )

        st.write("")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Clear Chat", use_container_width=True):
                _clear_chat()
                st.rerun()
        with col2:
            if st.button("Logout", use_container_width=True):
                _logout()
                st.rerun()
    return target_dept


def _render_empty_state() -> None:
    role = st.session_state.role or "general"
    name = html.escape(str(st.session_state.username or ""))
    st.markdown(
        f"""
        <div class="fb-welcome">
          <h2>Welcome, {name}</h2>
          <p>Ask about the documents and data your role can access. Answers cite their sources,
          and anything outside your role is refused.</p>
          <div class="fb-try">Try asking</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.container(key="examples"):
        questions = EXAMPLE_QUESTIONS.get(role, EXAMPLE_QUESTIONS["general"])
        cols = st.columns(2)
        for i, question in enumerate(questions):
            with cols[i % 2]:
                if st.button(question, key=f"example_{i}", use_container_width=True):
                    st.session_state.pending_prompt = question
                    st.rerun()


def _render_chat_page() -> None:
    pending_prompt: Optional[str] = st.session_state.pop("pending_prompt", None)
    target_dept = _render_sidebar()
    _render_header()

    welcome = st.empty()
    if not st.session_state.messages and not pending_prompt:
        with welcome.container():
            _render_empty_state()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            sources: List[Dict[str, Any]] = msg.get("sources") or []
            if msg["role"] == "assistant" and sources:
                _render_sources(sources)

    submission = st.chat_input(
        "Ask about FinSolve docs, or attach a file (.pdf, .md, .txt, .csv)",
        accept_file="multiple",
        file_type=["pdf", "md", "markdown", "txt", "csv"],
    )
    if submission:
        welcome.empty()
        if isinstance(submission, str):
            typed_text = submission.strip()
            attached_files: List[Any] = []
        else:
            typed_text = (getattr(submission, "text", "") or "").strip()
            attached_files = list(getattr(submission, "files", []) or [])
    elif pending_prompt:
        typed_text = pending_prompt
        attached_files = []
    else:
        return

    attached_names: List[str] = []
    upload_ok = True
    if attached_files:
        if not target_dept:
            st.error("Your role does not have permission to upload documents.")
            upload_ok = False
        else:
            with st.spinner("Indexing attached file(s)..."):
                for fobj in attached_files:
                    try:
                        res = _upload_document(
                            filename=fobj.name,
                            content=fobj.getvalue(),
                            content_type=getattr(fobj, "type", None) or "application/octet-stream",
                            department=target_dept,
                        )
                        attached_names.append(res["filename"])
                    except PermissionError as exc:
                        st.error(str(exc))
                        upload_ok = False
                        break
                    except httpx.ConnectError:
                        st.error(f"Cannot connect to FinBot API at {API_BASE_URL}.")
                        upload_ok = False
                        break
                    except Exception as exc:
                        st.error(f"Upload failed for '{fobj.name}': {exc}")
                        upload_ok = False
                        break

    if upload_ok and (typed_text or attached_names):
        if attached_names:
            attachment_badge = ", ".join(f"`{name}`" for name in attached_names)
            display_prompt = (
                f"📎 Uploaded to `{target_dept}`: {attachment_badge}\n\n{typed_text}"
                if typed_text
                else f"📎 Uploaded to `{target_dept}`: {attachment_badge} — Explain this document."
            )
            query_prompt = (
                f"Regarding the uploaded file '{attached_names[-1]}': {typed_text}"
                if typed_text
                else f"Explain and summarize the uploaded document '{attached_names[-1]}'."
            )
        else:
            display_prompt = typed_text
            query_prompt = typed_text

        st.session_state.messages.append({"role": "user", "content": display_prompt})
        with st.chat_message("user"):
            st.markdown(display_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    data = _send_chat(query_prompt, top_k=st.session_state.top_k)
                    answer = data["answer"]
                    sources = data.get("sources", [])
                    st.markdown(answer)
                    if sources:
                        _render_sources(sources)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer, "sources": sources}
                    )
                except PermissionError as exc:
                    st.error(str(exc))
                except httpx.ConnectError:
                    st.error(f"Cannot connect to FinBot API at {API_BASE_URL}.")
                except Exception as exc:
                    st.error(f"Request failed: {exc}")


def main() -> None:
    st.set_page_config(page_title="FinBot — Secure Enterprise Assistant", page_icon="🔐", layout="wide")
    st.markdown(_CSS, unsafe_allow_html=True)
    _init_state()
    if not st.session_state.token:
        _render_login_page()
    else:
        _render_chat_page()


if __name__ == "__main__":
    main()

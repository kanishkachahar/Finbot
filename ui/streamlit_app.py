"""Streamlit frontend for FinBot RBAC-secured enterprise chatbot."""

from __future__ import annotations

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
    "engineering": "#2563EB",
    "finance": "#059669",
    "hr": "#D97706",
    "marketing": "#7C3AED",
    "general": "#4B5563",
    "c_level": "#DC2626",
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
]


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


def _render_role_badge(role: str) -> None:
    color = ROLE_COLORS.get(role, "#374151")
    label = role.upper()
    st.markdown(
        f"""
        <div style="display:inline-block;padding:4px 12px;border-radius:999px;
                    background-color:{color};color:white;font-weight:600;
                    font-size:0.85rem;letter-spacing:0.04em;">
            ROLE: {label}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_login_page() -> None:
    st.title("FinBot — Secure Enterprise Assistant")
    st.caption("Role-Based Access Controlled RAG Chatbot for FinSolve Technologies")

    col_left, col_mid, col_right = st.columns([1, 2, 1])
    with col_mid:
        st.subheader("Sign In")
        with st.form("login_form", clear_on_submit=False):
            username = st.text_input("Username", placeholder="e.g. Tony")
            password = st.text_input("Password", type="password", placeholder="Enter password")
            submitted = st.form_submit_button("Log In", use_container_width=True)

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
            with st.expander("Demo Accounts (All 8 Seeded Accounts)"):
                st.markdown(
                    "| Username | Password | Role |\n|---|---|---|\n"
                    + "\n".join(f"| `{u}` | `{p}` | `{r}` |" for u, p, r in DEMO_ACCOUNTS)
                )


def _render_chat_page() -> None:
    with st.sidebar:
        st.header("Session Profile")
        st.write(f"**User:** {st.session_state.username}")
        _render_role_badge(st.session_state.role or "general")
        st.write("")
        depts = ", ".join(f"`{d}`" for d in st.session_state.allowed_departments)
        st.markdown(f"**Permitted Collections:** {depts}")
        st.divider()
        upload_depts = st.session_state.upload_departments
        target_dept: Optional[str] = None
        if upload_depts:
            target_dept = st.selectbox("Upload Department", options=upload_depts, key="upload_dept")
        else:
            st.caption("Uploads: read-only for your role.")
        if st.session_state.uploaded_docs:
            st.caption("Uploaded Docs (accessible to your role):")
            for doc in st.session_state.uploaded_docs:
                owner = f" by `{doc['uploaded_by']}`" if doc.get("uploaded_by") else ""
                st.markdown(f"- `{doc['department']}/{doc['filename']}`{owner} ({doc['chunks']} chunks)")

        st.divider()
        st.session_state.top_k = st.slider("Top-K Chunks", min_value=1, max_value=10, value=st.session_state.top_k)

        col1, col2 = st.columns(2)
        with col1:
            if st.button("Clear Chat", use_container_width=True):
                _clear_chat()
                st.rerun()
        with col2:
            if st.button("Logout", use_container_width=True):
                _logout()
                st.rerun()

    col_title, col_badge = st.columns([4, 1])
    with col_title:
        st.title("FinBot Assistant")
    with col_badge:
        st.write("")
        _render_role_badge(st.session_state.role or "general")

    st.caption("Chat generally or ask questions grounded in documents your role is authorized to access.")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            sources: List[Dict[str, Any]] = msg.get("sources") or []
            if msg["role"] == "assistant" and sources:
                with st.expander(f"Sources ({len(sources)})"):
                    for src in sources:
                        st.markdown(
                            f"- **{src['department']}** / `{src['source_file']}` — "
                            f"*{src['section']}* (score: `{src['score']:.3f}`)"
                        )

    submission = st.chat_input(
        "Chat, ask about FinSolve docs, or attach a file (.pdf, .md, .txt, .csv)...",
        accept_file="multiple",
        file_type=["pdf", "md", "markdown", "txt", "csv"],
    )
    if submission:
        if isinstance(submission, str):
            typed_text = submission.strip()
            attached_files: List[Any] = []
        else:
            typed_text = (getattr(submission, "text", "") or "").strip()
            attached_files = list(getattr(submission, "files", []) or [])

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
                            with st.expander(f"Sources ({len(sources)})"):
                                for src in sources:
                                    st.markdown(
                                        f"- **{src['department']}** / `{src['source_file']}` — "
                                        f"*{src['section']}* (score: `{src['score']:.3f}`)"
                                    )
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
    st.set_page_config(page_title="FinBot — RBAC RAG Chatbot", page_icon="🔐", layout="wide")
    _init_state()
    if not st.session_state.token:
        _render_login_page()
    else:
        _render_chat_page()


if __name__ == "__main__":
    main()

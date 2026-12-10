"""FastAPI application entrypoint for FinBot RBAC RAG service."""

from __future__ import annotations

import json
import logging
import uuid
from typing import List, Optional

import httpx
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.audit import get_audit_logger, sanitize_log_value
from app.auth import authenticate_user, create_access_token, get_current_user
from app.config import get_settings
from app.ingest import (
    MAX_UPLOAD_BYTES,
    UploadInjectionError,
    UploadOwnershipError,
    ingest_file_content,
    list_uploaded_documents,
)
from app.rag import LLMConfigurationError, answer_query, get_history_store, get_qdrant_client
from app.rbac import get_allowed_departments, get_upload_departments
from app.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    LoginRequest,
    TokenResponse,
    UploadedDocumentInfo,
    UploadPermissionsResponse,
    UploadResponse,
    UserInfo,
)

settings = get_settings()

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("finbot.api")

app = FastAPI(
    title="FinBot RBAC RAG API",
    version="1.1.0",
    description="Role-Based Access Controlled internal enterprise RAG chatbot.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


def _client_ip(request: Request) -> str:
    direct_ip = request.client.host if request.client else "unknown"
    proxy_count = get_settings().trusted_proxy_count
    if proxy_count > 0:
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            parts = [p.strip() for p in forwarded.split(",") if p.strip()]
            if len(parts) >= proxy_count:
                return parts[-proxy_count]
    return direct_ip


@app.post("/auth/login", response_model=TokenResponse, tags=["Auth"])
def login(payload: LoginRequest, request: Request) -> TokenResponse:
    """Authenticate employee credentials and issue a signed JWT."""
    user = authenticate_user(payload.username, payload.password, client_ip=_client_ip(request))
    token = create_access_token(username=user.username, role=user.role)
    logger.info(
        json.dumps(
            {
                "event": "login_success",
                "user": sanitize_log_value(user.username, 64),
                "role": user.role,
            }
        )
    )
    return TokenResponse(
        access_token=token,
        username=user.username,
        role=user.role,
        expires_in_minutes=get_settings().jwt_expire_minutes,
    )


@app.get("/me", response_model=UserInfo, tags=["Auth"])
def read_me(current_user: dict = Depends(get_current_user)) -> UserInfo:
    """Return the authenticated user's profile and permitted departments."""
    role = current_user["role"]
    return UserInfo(
        username=current_user["username"],
        role=role,
        allowed_departments=get_allowed_departments(role),
    )


@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
def chat(
    payload: ChatRequest,
    current_user: dict = Depends(get_current_user),
) -> ChatResponse:
    """Answer an employee question strictly from documents permitted to their JWT role."""
    username = current_user["username"]
    role = current_user["role"]
    session_id = payload.session_id or str(uuid.uuid4())
    logger.info(
        json.dumps(
            {
                "event": "chat_request",
                "user": sanitize_log_value(username, 64),
                "role": role,
                "session_id": sanitize_log_value(session_id, 128),
            }
        )
    )

    try:
        result = answer_query(
            username=username,
            role=role,
            query=payload.message,
            session_id=session_id,
            top_k=payload.top_k,
        )
    except LLMConfigurationError:
        logger.exception("LLM provider is missing required configuration")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LLM provider is not configured (missing API key).",
        )
    except httpx.HTTPError:
        logger.exception("Upstream LLM request failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Upstream LLM provider unavailable.",
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return ChatResponse(
        answer=str(result["answer"]),
        sources=list(result["sources"]),
        role=str(result["role"]),
        session_id=str(result["session_id"]),
    )


@app.post("/chat/clear", tags=["Chat"])
def clear_chat(
    session_id: str = Query(..., min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_-]{1,128}$"),
    current_user: dict = Depends(get_current_user),
) -> dict:
    """Clear conversation history for the authenticated user's session."""
    get_history_store().clear(current_user["username"], session_id)
    return {"status": "cleared", "session_id": session_id}


@app.post("/documents/upload", response_model=UploadResponse, tags=["Documents"])
async def upload_document(
    file: UploadFile = File(...),
    department: Optional[str] = Form(default=None),
    current_user: dict = Depends(get_current_user),
) -> UploadResponse:
    """Upload and index a document (.pdf, .md, .markdown, .txt, .csv) into an upload-permitted department."""
    username = current_user["username"]
    role = current_user["role"]
    upload_depts = get_upload_departments(role)

    if not upload_depts:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Role '{role}' is not authorized to upload documents.",
        )

    target_dept = (department or "").strip().lower()
    if not target_dept:
        non_general = [d for d in upload_depts if d != "general"]
        target_dept = non_general[0] if non_general else upload_depts[0]

    if target_dept not in upload_depts:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Role '{role}' is not authorized to upload documents to '{target_dept}'.",
        )

    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Uploaded file exceeds maximum allowed size ({MAX_UPLOAD_BYTES // (1024 * 1024)} MB).",
        )

    try:
        result = await run_in_threadpool(
            ingest_file_content,
            filename=file.filename or "",
            content=content,
            department=target_dept,
            uploaded_by=username,
            client=get_qdrant_client(),
        )
    except UploadOwnershipError as exc:
        get_audit_logger().log_event(
            username=username,
            role=role,
            session_id="upload",
            query=f"upload_overwrite_denied:{sanitize_log_value(file.filename or '', 80)}->{target_dept}",
            sources=[],
            status="upload_denied_ownership",
            retrieved_count=0,
        )
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except UploadInjectionError as exc:
        get_audit_logger().log_event(
            username=username,
            role=role,
            session_id="upload",
            query=f"upload_injection_blocked:{sanitize_log_value(file.filename or '', 80)}->{target_dept}",
            sources=[],
            status="upload_rejected_injection",
            retrieved_count=0,
        )
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    get_audit_logger().log_event(
        username=username,
        role=role,
        session_id="upload",
        query=f"upload:{result['filename']}->{target_dept}",
        sources=[f"{target_dept}/{result['filename']}"],
        status="uploaded",
        retrieved_count=int(result["chunks_indexed"]),
    )
    return UploadResponse(**result)


@app.get("/documents/upload-permissions", response_model=UploadPermissionsResponse, tags=["Documents"])
def get_upload_permissions(current_user: dict = Depends(get_current_user)) -> UploadPermissionsResponse:
    """Return departments the authenticated user's role is authorized to upload documents into."""
    role = current_user["role"]
    return UploadPermissionsResponse(role=role, upload_departments=get_upload_departments(role))


@app.get("/documents/uploads", response_model=List[UploadedDocumentInfo], tags=["Documents"])
def get_uploaded_documents(current_user: dict = Depends(get_current_user)) -> List[UploadedDocumentInfo]:
    """List uploaded documents visible to the authenticated user's role."""
    items = list_uploaded_documents(role=current_user["role"], client=get_qdrant_client())
    return [UploadedDocumentInfo(**item) for item in items]


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health() -> HealthResponse:
    """Report API, vector store, retrieval mode, and LLM provider readiness."""
    cfg = get_settings()
    indexed_chunks = 0
    vector_status = "ok"
    try:
        client = get_qdrant_client()
        existing = {c.name for c in client.get_collections().collections}
        if cfg.qdrant_collection in existing:
            indexed_chunks = int(
                client.count(collection_name=cfg.qdrant_collection, exact=True).count
            )
    except Exception as exc:
        logger.warning("Vector store health check warning: %s", exc)
        vector_status = "degraded"

    return HealthResponse(
        status="ok" if vector_status == "ok" else "degraded",
        vector_store=vector_status,
        llm_provider=cfg.llm_provider,
        retrieval_mode=cfg.retrieval_mode,
        demo_mode=cfg.demo_mode,
        indexed_chunks=indexed_chunks,
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail},
        headers=exc.headers,
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    safe_errors = [
        {"loc": list(err.get("loc", ())), "msg": str(err.get("msg", "")), "type": str(err.get("type", ""))}
        for err in exc.errors()
    ]
    return JSONResponse(
        status_code=422,
        content={"detail": "Invalid request payload", "errors": safe_errors},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled server exception on %s", sanitize_log_value(request.url.path, 128))
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error"},
    )

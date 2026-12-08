"""FastAPI application entrypoint for FinBot RBAC RAG service."""

from __future__ import annotations

import json
import logging
import uuid

import httpx
from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.audit import sanitize_log_value
from app.auth import authenticate_user, create_access_token, get_current_user
from app.config import get_settings
from app.rag import answer_query, get_history_store, get_qdrant_client
from app.rbac import get_allowed_departments
from app.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    LoginRequest,
    TokenResponse,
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
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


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

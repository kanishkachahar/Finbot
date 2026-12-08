"""FastAPI application entrypoint for FinBot RBAC RAG service."""

from __future__ import annotations

import logging
import uuid

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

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
    format='{"time":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":"%(message)s"}',
)
logger = logging.getLogger("finbot.api")

app = FastAPI(
    title="FinBot RBAC RAG API",
    version="1.0.0",
    description="Role-Based Access Controlled internal enterprise RAG chatbot.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


@app.post("/auth/login", response_model=TokenResponse, tags=["Auth"])
def login(payload: LoginRequest) -> TokenResponse:
    """Authenticate employee credentials and issue a signed JWT."""
    user = authenticate_user(payload.username, payload.password)
    token = create_access_token(username=user.username, role=user.role)
    logger.info("User logged in: user=%s role=%s", user.username, user.role)
    return TokenResponse(
        access_token=token,
        username=user.username,
        role=user.role,
        expires_in_minutes=settings.jwt_expire_minutes,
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
    logger.info("Chat query received: user=%s role=%s session=%s", username, role, session_id)

    try:
        result = answer_query(
            username=username,
            role=role,
            query=payload.message,
            session_id=session_id,
            top_k=payload.top_k,
        )
    except httpx.HTTPError as exc:
        logger.exception("Upstream LLM request failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"LLM provider error ({settings.llm_provider}): {exc}",
        ) from exc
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
    session_id: str,
    current_user: dict = Depends(get_current_user),
) -> dict:
    """Clear conversation history for the authenticated user's session."""
    get_history_store().clear(current_user["username"], session_id)
    return {"status": "cleared", "session_id": session_id}


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health() -> HealthResponse:
    """Report API, vector store, and LLM provider readiness."""
    indexed_chunks = 0
    vector_status = "ok"
    try:
        client = get_qdrant_client()
        existing = {c.name for c in client.get_collections().collections}
        if settings.qdrant_collection in existing:
            indexed_chunks = int(
                client.count(collection_name=settings.qdrant_collection, exact=True).count
            )
    except Exception as exc:
        logger.warning("Vector store health check warning: %s", exc)
        vector_status = "degraded"

    return HealthResponse(
        status="ok" if vector_status == "ok" else "degraded",
        vector_store=vector_status,
        llm_provider=settings.llm_provider,
        indexed_chunks=indexed_chunks,
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled server exception on %s", request.url.path)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error"},
    )

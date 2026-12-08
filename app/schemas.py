"""Pydantic request and response schemas for the FinBot API."""

from typing import List, Optional
from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    """Credentials payload for POST /auth/login."""

    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=128)


class TokenResponse(BaseModel):
    """JWT access token response."""

    access_token: str
    token_type: str = "bearer"
    username: str
    role: str
    expires_in_minutes: int


class UserInfo(BaseModel):
    """Authenticated user profile returned by GET /me."""

    username: str
    role: str
    allowed_departments: List[str]


class ChatRequest(BaseModel):
    """User query payload for POST /chat."""

    message: str = Field(..., min_length=1, max_length=2000)
    session_id: Optional[str] = Field(default=None, max_length=128)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)


class SourceCitation(BaseModel):
    """Document source citation attached to a chat response."""

    department: str
    source_file: str
    section: str
    score: float


class ChatResponse(BaseModel):
    """Structured chat response with grounded answer and citations."""

    answer: str
    sources: List[SourceCitation]
    role: str
    session_id: str


class HealthResponse(BaseModel):
    """Service health status."""

    status: str
    vector_store: str
    llm_provider: str
    indexed_chunks: int

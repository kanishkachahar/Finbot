"""Pydantic request and response schemas for the FinBot API."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def _clean_text(value: str) -> str:
    cleaned = _CONTROL_CHAR_RE.sub("", value).strip()
    if not cleaned:
        raise ValueError("Input must not be empty or whitespace-only")
    return cleaned


class LoginRequest(BaseModel):
    """Credentials payload for POST /auth/login."""

    model_config = ConfigDict(extra="forbid")

    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=128)

    @field_validator("username")
    @classmethod
    def validate_username(cls, v: str) -> str:
        return _clean_text(v)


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

    model_config = ConfigDict(extra="forbid")

    message: str = Field(..., min_length=1, max_length=2000)
    session_id: Optional[str] = Field(default=None, max_length=128)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)

    @field_validator("message")
    @classmethod
    def validate_message(cls, v: str) -> str:
        cleaned = _clean_text(v)
        if len(cleaned) > 2000:
            raise ValueError("Message exceeds maximum length of 2000 characters")
        return cleaned

    @field_validator("session_id")
    @classmethod
    def validate_session_id(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip()
        if not _SESSION_ID_RE.match(cleaned):
            raise ValueError("session_id must contain only alphanumeric characters, '-' or '_'")
        return cleaned


@dataclass(frozen=True)
class RetrievedChunk:
    """Single chunk returned from RBAC-filtered Qdrant retrieval."""

    text: str
    department: str
    source_file: str
    section: str
    score: float
    allowed_roles: List[str]
    is_upload: bool = False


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
    retrieval_mode: str
    demo_mode: bool
    indexed_chunks: int


class UploadResponse(BaseModel):
    """Response returned after uploading and indexing a document."""

    filename: str
    department: str
    chunks_indexed: int
    total_indexed: int
    uploaded_by: str = ""


class UploadedDocumentInfo(BaseModel):
    """Metadata summary for a user-uploaded document."""

    filename: str
    department: str
    chunks: int
    uploaded_by: str = ""


class UploadPermissionsResponse(BaseModel):
    """Permitted upload departments for the authenticated user's role."""

    role: str
    upload_departments: List[str]

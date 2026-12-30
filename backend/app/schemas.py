"""Pydantic v2 request and response DTOs."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field


# ---------- Health ----------
class HealthResponse(BaseModel):
    status: str
    db_connected: bool
    model: str


# ---------- Auth ----------
class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=80)
    email: EmailStr
    password: str = Field(..., min_length=6, max_length=72)


class LoginRequest(BaseModel):
    identifier: str | None = Field(default=None, min_length=1, max_length=150)
    email: EmailStr | None = None
    password: str = Field(..., min_length=1, max_length=72)


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    username: str
    email: str
    created_at: datetime
    first_name: str | None = None
    last_name: str | None = None
    dob: str | None = None
    gender: str | None = None
    phone: str | None = None
    location: str | None = None
    has_avatar: bool = False
    avatar_updated_at: str | None = None


class ProfileUpdateRequest(BaseModel):
    username: str | None = Field(default=None, min_length=3, max_length=80)
    first_name: str | None = Field(default=None, max_length=80)
    last_name: str | None = Field(default=None, max_length=80)
    dob: str | None = Field(default=None, max_length=20)
    gender: str | None = Field(default=None, max_length=30)
    phone: str | None = Field(default=None, max_length=30)
    location: str | None = Field(default=None, max_length=120)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


# ---------- Documents ----------
class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    filename: str
    file_size_bytes: int
    chunk_count: int
    status: str
    uploaded_at: datetime


# ---------- Sessions & Messages ----------
class SessionCreateRequest(BaseModel):
    title: str = Field(default="New Chat", min_length=1, max_length=200)


class SessionUpdateRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)


class SessionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    created_at: datetime


class SourceItem(BaseModel):
    document_name: str
    page: int
    score: float
    excerpt: str


class LatencyInfo(BaseModel):
    retrieval_ms: float = 0.0
    llm_ms: float = 0.0
    total_latency_ms: float = 0.0
    prompt_tokens: int | None = None
    response_tokens: int | None = None


class FeedbackOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    query_log_id: int
    rating: int
    comment: str | None = None
    created_at: datetime


class MessageOut(BaseModel):
    query_log_id: int
    session_id: int
    user_query: str
    bot_response: str
    mode: Literal["rag", "general"]
    sources: list[SourceItem] = Field(default_factory=list)
    latency: LatencyInfo | None = None
    feedback: FeedbackOut | None = None
    model_name: str
    created_at: datetime


# ---------- Chat ----------
class ChatRequest(BaseModel):
    session_id: int | None = None
    query: str = Field(..., min_length=1, max_length=8000)
    use_rag: bool = True
    attached_doc_ids: list[int] | None = None
    client_datetime: str | None = Field(default=None, max_length=120)


class ChatResponse(BaseModel):
    session_id: int
    query_log_id: int
    answer: str
    mode: Literal["rag", "general"]
    sources: list[SourceItem] = Field(default_factory=list)
    latency: LatencyInfo


class GuestHistoryTurn(BaseModel):
    user_query: str = Field(..., max_length=8000)
    bot_response: str = Field(..., max_length=16000)


class GuestChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=8000)
    history: list[GuestHistoryTurn] = Field(default_factory=list)
    guest_id: str | None = Field(default=None, max_length=100)
    use_rag: bool = True
    attached_doc_ids: list[int] | None = None
    client_datetime: str | None = Field(default=None, max_length=120)


class GuestChatResponse(BaseModel):
    answer: str
    mode: Literal["rag", "general"] = "general"
    sources: list[SourceItem] = Field(default_factory=list)
    latency: LatencyInfo


# ---------- Feedback ----------
class FeedbackRequest(BaseModel):
    query_log_id: int
    rating: Literal[1, -1]
    comment: str | None = Field(default=None, max_length=1000)


# ---------- Analytics ----------
class RecentLogItem(BaseModel):
    query_log_id: int | None
    created_at: datetime
    mode: str
    query_preview: str
    retrieval_ms: float
    llm_ms: float
    total_latency_ms: float
    prompt_tokens: int | None = None
    response_tokens: int | None = None
    status_code: int
    error_message: str | None = None
    rating: int | None = None
    comment: str | None = None


class AnalyticsResponse(BaseModel):
    total_queries: int
    rag_queries: int
    general_queries: int
    avg_retrieval_ms: float
    avg_llm_ms: float
    avg_total_latency_ms: float
    positive_feedback: int
    negative_feedback: int
    satisfaction_rate_pct: float
    recent_logs: list[RecentLogItem]

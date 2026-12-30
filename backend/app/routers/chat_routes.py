"""Session management and RAG-aware multi-turn chat endpoints."""

from __future__ import annotations

import json
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth import chat_rate_limiter, enforce_chat_rate_limit, get_current_user
from app.config import settings
from app.database import get_db
from app.llm import LLMCallError, generate_answer, generate_answer_stream
from app.models import ChatSession, Document, LatencyLog, QueryLog, User, UserFeedback
from app.rag import (
    DocumentExtractionError,
    EmbeddingError,
    _cosine_search_arrays,
    chunk_pages,
    embed_texts,
    extract_pages,
    get_overview_chunks,
    has_indexed_vectors,
    sample_overview_from_chunks,
    search_similar,
)
from app.schemas import (
    ChatRequest,
    ChatResponse,
    FeedbackOut,
    GuestChatRequest,
    GuestChatResponse,
    LatencyInfo,
    MessageOut,
    SessionCreateRequest,
    SessionOut,
    SessionUpdateRequest,
    SourceItem,
)

router = APIRouter(prefix="/api", tags=["chat"])

_RESET_CONTEXT_RE = re.compile(
    r"\b(forget\s+(the\s+)?(above|previous|prior|earlier|all|everything|old)|"
    r"ignore\s+(the\s+)?(above|previous|prior|earlier|all|everything|document|documents|pdf|file)|"
    r"start\s+(a\s+)?(fresh|new\s+topic)|"
    r"reset\s+(the\s+)?(context|chat|conversation)|"
    r"never\s*mind\s+(the\s+)?(above|previous|that))\b",
    re.IGNORECASE,
)

_DOC_MENTION_RE = re.compile(
    r"\b(pdf|txt|doc|docs|document|documents|resume|cv|file|files|uploaded|upload|attached|"
    r"page|pages|policy|policies|report|contract|handbook|manual|notes|section|chapter|"
    r"excerpt|excerpts|summarize|summary|source|sources|cite|citation|citations|"
    r"knowledge\s+base|according\s+to|based\s+on)\b",
    re.IGNORECASE,
)

_POSSESSIVE_DOC_HINT_RE = re.compile(
    r"\b("
    r"my\s+(resume|cv|pdf|doc|docs|document|documents|file|files|notes|skills|experience|"
    r"education|internship|internships|project|projects|work|profile|qualifications|"
    r"background|report|policy|contract|summary|handbook|manual|details)|"
    r"(this|that)\s+(doc|document|file|pdf|page|text|resume|report|policy|contract)|"
    r"(from|in)\s+the\s+(doc|document|pdf|file|resume|report|policy|contract|text|page|notes|handbook|manual|uploaded)|"
    r"what\s+does\s+(it|this|that)\s+say"
    r")\b",
    re.IGNORECASE,
)

_SMALL_TALK_RE = re.compile(
    r"^(hi+|hello+|hey+|yo+|sup|hola|namaste|"
    r"good\s+(morning|afternoon|evening|night)|"
    r"how\s+are\s+you(\s+doing)?|what'?s\s+up|"
    r"thanks?(\s+a\s+lot|\s+so\s+much)?|thank\s+you(\s+so\s+much)?|"
    r"ok(ay)?|cool|nice|great|awesome|got\s+it|sure|bye+|goodbye|see\s+you)[!.,? ]*$",
    re.IGNORECASE,
)

_DATETIME_QUERY_RE = re.compile(
    r"\b("
    r"current\s+(date|time|day|month|year)|"
    r"what\s+(time|date|day|month|year)\s+(is\s+it|is\s+today|is\s+tomorrow|was\s+yesterday)|"
    r"what'?s\s+(the\s+)?(time|date|day)|"
    r"today'?s\s+date|date\s+today|today|tomorrow|yesterday|"
    r"date\s+and\s+time|time\s+and\s+date|"
    r"time\s+right\s+now|right\s+now|"
    r"my\s+age|how\s+old|age\s+am\s+i"
    r")\b",
    re.IGNORECASE,
)

_PROFILE_QUERY_RE = re.compile(
    r"\b("
    r"my\s+(name|first\s+name|last\s+name|full\s+name|username|dob|date\s+of\s+birth|birth\s*date|"
    r"birthday|birth\s+day|age|gender|sex|city|location|place|address|hometown|email|mail|"
    r"phone|mobile|number|profile|details|info|information|personal\s+details|saved\s+details|"
    r"favorite|favourite|height|weight|color|colour|hobby|hobbies|job|salary|college|school)|"
    r"what(\s+is|'s)\s+my\s+[a-z]+|"
    r"who\s+am\s+i|"
    r"how\s+old\s+am\s+i|"
    r"where\s+(do\s+i\s+live|am\s+i\s+from)|"
    r"am\s+i\s+(a\s+)?(boy|girl|male|female|man|woman|guy|lady|single|married)|"
    r"(how|why)\s+do\s+you\s+know\s+(i\s+am|i'?m|my\b|that\s+i\b)|"
    r"do\s+you\s+know\s+(my\b|who\s+i\s+am|where\s+i\s+live|how\s+old\s+i\s+am|anything\s+about\s+me)|"
    r"tell\s+me\s+(my\b|about\s+me|about\s+myself|what\s+you\s+know\s+about\s+me)|"
    r"what\s+do\s+you\s+know\s+about\s+me|"
    r"when\s+(is\s+my\s+birthday|was\s+i\s+born)|"
    r"i\s+(like|love|have\s+a\s+crush\s+on)\s+a\s+(boy|girl|guy|man|woman)"
    r")\b",
    re.IGNORECASE,
)


def _is_datetime_query(text: str) -> bool:
    return bool(_DATETIME_QUERY_RE.search(text))


def _is_profile_query(text: str) -> bool:
    return bool(_PROFILE_QUERY_RE.search(text))


def _needs_profile_context(
    query_text: str,
    user: User | None,
    history: list[tuple[str, str]] | None = None,
) -> bool:
    """Attach profile facts on direct profile questions, self-name mentions, or immediate follow-ups."""
    if _is_profile_query(query_text):
        return True
    if user is not None:
        lower = query_text.lower()
        for val in (user.first_name, user.last_name, user.username, user.location):
            clean = (val or "").strip().lower()
            if len(clean) >= 3 and clean in lower:
                return True
    if history and _is_profile_query(history[-1][0]):
        return True
    return False


def _build_user_profile_context(user: User | None) -> str:
    """Format saved user profile details concisely for grounded personal answers."""
    if user is None:
        return "Guest user (not signed in; no saved profile details)."
    full_name = " ".join(p for p in [user.first_name, user.last_name] if p and p.strip()).strip()
    lines = [
        f"- Full Name: {full_name or 'Not provided'}",
        f"- Username: {user.username or 'Not provided'}",
        f"- Date of Birth: {user.dob.strip() if user.dob and user.dob.strip() else 'Not provided'}",
        f"- Gender: {user.gender.strip() if user.gender and user.gender.strip() else 'Not provided'}",
        f"- Location: {user.location.strip() if user.location and user.location.strip() else 'Not provided'}",
        f"- Email: {'Saved (hidden for privacy)' if user.email and user.email.strip() else 'Not provided'}",
        f"- Phone: {'Saved (hidden for privacy)' if user.phone and user.phone.strip() else 'Not provided'}",
    ]
    return "\n".join(lines)


def _resolve_device_datetime(query_text: str, client_datetime: str | None) -> str | None:
    """Inject local device clock only when the prompt actually asks about date/time."""
    if not _is_datetime_query(query_text):
        return None
    return (client_datetime or "").strip() or (
        datetime.now().astimezone().strftime("%A, %B %d, %Y, %I:%M:%S %p (%Z)")
    )

_STOP_FILENAME_TOKENS = {"the", "and", "for", "new", "doc", "file", "pdf", "txt", "final", "copy", "v1", "v2"}


def _should_reset_context(text: str) -> bool:
    return bool(_RESET_CONTEXT_RE.search(text))


def _mentions_documents(text: str) -> bool:
    return bool(_DOC_MENTION_RE.search(text))


def _extract_tokens(value: str) -> set[str]:
    return {
        t
        for t in re.split(r"[^a-z0-9]+", value.lower())
        if len(t) >= 4 and t not in _STOP_FILENAME_TOKENS
    }


def _match_doc_id_by_filename(text: str, user_docs: list[tuple[int, str]]) -> int | None:
    """Return doc_id if the user's message explicitly mentions a specific uploaded file."""
    lower_text = text.lower()
    # 1. Exact filename or stem match (handles underscores, hyphens, spaces, parens)
    for doc_id, name in user_docs:
        lower_name = name.lower()
        stem = re.sub(r"\.[^.]+$", "", lower_name).strip()
        if lower_name in lower_text or (len(stem) >= 4 and stem in lower_text):
            return doc_id

    # 2. Alphanumeric token overlap (so 'project atlas' matches 'Project_Atlas.pdf')
    query_tokens = set(re.split(r"[^a-z0-9]+", lower_text))
    best_id: int | None = None
    best_hits = 0
    for doc_id, name in user_docs:
        stem = re.sub(r"\.[^.]+$", "", name)
        file_tokens = _extract_tokens(stem)
        hits = len(file_tokens & query_tokens)
        if hits > best_hits:
            best_hits = hits
            best_id = doc_id
    return best_id


def _mentions_filename_token(text: str, filenames: list[str]) -> bool:
    return _match_doc_id_by_filename(text, [(i, name) for i, name in enumerate(filenames)]) is not None


def _is_small_talk(text: str) -> bool:
    return bool(_SMALL_TALK_RE.match(text.strip()))


_SUMMARY_OR_EXPLAIN_RE = re.compile(
    r"^\s*("
    r"(please\s+|can\s+you\s+)?(explain|describe|summarize|sum\s+up|review|analyze|break\s+down)"
    r"(\s+(this|it|that|the\s+\w+|\w+\.(pdf|txt)))?"
    r"(\s+(in\s+(short|brief|simple(\s+terms)?|detail|details)|briefly|simply|shortly|clearly))?|"
    r"(please\s+|can\s+you\s+)?(give(\s+me)?|share|list|write|show)?(\s+a|\s+the)?\s*"
    r"(overview|summary|short\s+summary|brief\s+summary|short\s+notes?|"
    r"key\s+points|main\s+points|important\s+points|bullet\s+points|highlights|tldr|tl;dr|gist)|"
    r"what\s+is\s+(this|it)(\s+about)?|"
    r"tell\s+me\s+about\s+(this|it)|"
    r"in\s+(short|brief)"
    r")[.!? ]*$",
    re.IGNORECASE,
)


def _is_overview_query(text: str) -> bool:
    return bool(_SUMMARY_OR_EXPLAIN_RE.search(text))


def _needs_rag(
    query_text: str,
    reset_context: bool,
    filenames: list[str],
    has_prior_turns: bool = False,
    last_turn_was_rag: bool = False,
) -> bool:
    """Only invoke local Ollama embeddings/retrieval when the query clearly needs documents."""
    if _is_small_talk(query_text):
        return False
    explicit_doc = _mentions_documents(query_text) or _mentions_filename_token(query_text, filenames)
    if _is_datetime_query(query_text) and not explicit_doc:
        return False
    if reset_context:
        return explicit_doc
    if explicit_doc:
        return True
    if _POSSESSIVE_DOC_HINT_RE.search(query_text):
        return True
    # Standalone explain/summarize prompts (e.g. "explain in short" right after upload)
    # should read the attached document when there is no unrelated prior topic to explain.
    if _is_overview_query(query_text) and (not has_prior_turns or last_turn_was_rag):
        return True
    return False


def _safe_parse_sources(sources_json: str) -> list[SourceItem]:
    try:
        raw = json.loads(sources_json or "[]")
        if not isinstance(raw, list):
            return []
        return [SourceItem.model_validate(item) for item in raw]
    except Exception:
        return []


def _record_failed_latency(
    db: Session,
    user_id: int,
    retrieval_ms: float,
    llm_ms: float,
    total_latency_ms: float,
    status_code: int,
    error_message: str,
) -> None:
    db.add(
        LatencyLog(
            query_log_id=None,
            user_id=user_id,
            retrieval_ms=round(retrieval_ms, 2),
            llm_ms=round(llm_ms, 2),
            total_latency_ms=round(total_latency_ms, 2),
            prompt_tokens=None,
            response_tokens=None,
            status_code=status_code,
            error_message=error_message[:2000],
        )
    )
    db.commit()


# ---------- Sessions ----------
@router.get("/sessions", response_model=list[SessionOut])
def list_sessions(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[SessionOut]:
    sessions = db.scalars(
        select(ChatSession)
        .where(ChatSession.user_id == current_user.id)
        .order_by(ChatSession.created_at.desc(), ChatSession.id.desc())
    ).all()
    return [SessionOut.model_validate(s) for s in sessions]


@router.post("/sessions", response_model=SessionOut, status_code=status.HTTP_201_CREATED)
def create_session(
    payload: SessionCreateRequest | None = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SessionOut:
    title = (payload.title if payload else "New Chat").strip()[:200] or "New Chat"
    session = ChatSession(user_id=current_user.id, title=title)
    db.add(session)
    db.commit()
    db.refresh(session)
    return SessionOut.model_validate(session)


@router.patch("/sessions/{session_id}", response_model=SessionOut)
def rename_session(
    session_id: int,
    payload: SessionUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SessionOut:
    session = db.scalar(
        select(ChatSession).where(
            ChatSession.id == session_id,
            ChatSession.user_id == current_user.id,
        )
    )
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Chat session not found.",
        )
    new_title = payload.title.strip()[:200]
    if not new_title:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Session title must not be empty.",
        )
    session.title = new_title
    db.commit()
    db.refresh(session)
    return SessionOut.model_validate(session)


@router.delete("/sessions/{session_id}")
def delete_session(
    session_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    session = db.scalar(
        select(ChatSession).where(
            ChatSession.id == session_id,
            ChatSession.user_id == current_user.id,
        )
    )
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Chat session not found.",
        )
    db.delete(session)
    db.commit()
    return {"deleted": True, "session_id": session_id}


@router.delete("/messages/{query_log_id}")
def delete_message(
    query_log_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    """Delete a single user-owned chat turn (used by regenerate / edit & resend)."""
    turn = db.scalar(
        select(QueryLog).where(
            QueryLog.id == query_log_id,
            QueryLog.user_id == current_user.id,
        )
    )
    if turn is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Message not found.",
        )
    db.delete(turn)
    db.commit()
    return {"deleted": True, "query_log_id": query_log_id}


@router.get("/sessions/{session_id}/messages", response_model=list[MessageOut])
def get_session_messages(
    session_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[MessageOut]:
    session = db.scalar(
        select(ChatSession).where(
            ChatSession.id == session_id,
            ChatSession.user_id == current_user.id,
        )
    )
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Chat session not found.",
        )

    queries = db.scalars(
        select(QueryLog)
        .where(QueryLog.session_id == session_id, QueryLog.user_id == current_user.id)
        .order_by(QueryLog.created_at.asc(), QueryLog.id.asc())
    ).all()
    if not queries:
        return []

    query_ids = [q.id for q in queries]
    latency_rows = db.scalars(
        select(LatencyLog).where(LatencyLog.query_log_id.in_(query_ids))
    ).all()
    latency_by_qid = {row.query_log_id: row for row in latency_rows}

    feedback_rows = db.scalars(
        select(UserFeedback).where(
            UserFeedback.query_log_id.in_(query_ids),
            UserFeedback.user_id == current_user.id,
        )
    ).all()
    feedback_by_qid = {row.query_log_id: row for row in feedback_rows}

    messages: list[MessageOut] = []
    for q in queries:
        lat = latency_by_qid.get(q.id)
        fb = feedback_by_qid.get(q.id)
        mode: Literal["rag", "general"] = "rag" if q.mode == "rag" else "general"
        messages.append(
            MessageOut(
                query_log_id=q.id,
                session_id=q.session_id,
                user_query=q.user_query,
                bot_response=q.bot_response,
                mode=mode,
                sources=_safe_parse_sources(q.sources_json),
                latency=(
                    LatencyInfo(
                        retrieval_ms=lat.retrieval_ms,
                        llm_ms=lat.llm_ms,
                        total_latency_ms=lat.total_latency_ms,
                        prompt_tokens=lat.prompt_tokens,
                        response_tokens=lat.response_tokens,
                    )
                    if lat
                    else None
                ),
                feedback=FeedbackOut.model_validate(fb) if fb else None,
                model_name=q.model_name,
                created_at=q.created_at,
            )
        )
    return messages


# ---------- Guest Mode (stateless, in-memory only, zero DB/disk persistence) ----------
MAX_GUEST_DOCS = 2
_GUEST_TTL_SECONDS = 3600  # 1 hour idle cleanup
_GUEST_ALLOWED_EXTS = {".pdf", ".txt"}
_guest_lock = threading.Lock()
_guest_stores: dict[str, dict] = {}


def _cleanup_stale_guests_unlocked(now: float) -> None:
    expired = [
        gid
        for gid, store in _guest_stores.items()
        if now - store.get("last_used", now) > _GUEST_TTL_SECONDS
    ]
    for gid in expired:
        _guest_stores.pop(gid, None)


def _get_or_create_guest_store_unlocked(guest_id: str, now: float) -> dict:
    _cleanup_stale_guests_unlocked(now)
    store = _guest_stores.get(guest_id)
    if store is None:
        store = {
            "docs": [],
            "chunks": [],
            "vectors": np.empty((0, 0), dtype=np.float32),
            "next_doc_id": 1,
            "last_used": now,
        }
        _guest_stores[guest_id] = store
    else:
        store["last_used"] = now
    return store


@router.post("/chat/guest/documents/upload", status_code=status.HTTP_201_CREATED)
async def guest_upload_document(
    request: Request,
    guest_id: str = Form(..., min_length=6, max_length=100),
    file: UploadFile = File(...),
) -> dict[str, object]:
    """Upload up to 2 temporary PDF/TXT files into RAM for a guest session."""
    client_ip = request.client.host if request.client else "unknown"
    chat_rate_limiter.check(f"guest_upload:{client_ip}")

    now = time.monotonic()
    with _guest_lock:
        store = _get_or_create_guest_store_unlocked(guest_id, now)
        if len(store["docs"]) >= MAX_GUEST_DOCS:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"Guest upload limit reached ({MAX_GUEST_DOCS} files max). "
                    "Please sign in or create an account to upload more documents."
                ),
            )

    filename = Path(file.filename or "").name.strip()
    if not filename:
        raise HTTPException(status_code=400, detail="Missing filename.")
    if Path(filename).suffix.lower() not in _GUEST_ALLOWED_EXTS:
        raise HTTPException(status_code=400, detail="Only .pdf and .txt files are supported.")

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(file_bytes) > settings.MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(status_code=400, detail="File exceeds the 10 MB maximum upload limit.")

    try:
        pages = extract_pages(file_bytes, filename)
    except DocumentExtractionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Reserve a doc_id cleanly before embedding outside the lock
    with _guest_lock:
        store = _get_or_create_guest_store_unlocked(guest_id, time.monotonic())
        if len(store["docs"]) >= MAX_GUEST_DOCS:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"Guest upload limit reached ({MAX_GUEST_DOCS} files max). "
                    "Please sign in or create an account to upload more documents."
                ),
            )
        doc_id = store["next_doc_id"]
        store["next_doc_id"] += 1

    chunks = chunk_pages(pages=pages, doc_id=doc_id, user_id=0, filename=filename)
    if not chunks:
        raise HTTPException(status_code=400, detail="Document yielded no indexable text chunks.")

    try:
        vectors = embed_texts([c["text"] for c in chunks])
    except EmbeddingError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    doc_meta = {
        "id": doc_id,
        "filename": filename,
        "file_size_bytes": len(file_bytes),
        "chunk_count": len(chunks),
        "status": "indexed",
    }

    with _guest_lock:
        store = _get_or_create_guest_store_unlocked(guest_id, time.monotonic())
        if len(store["docs"]) >= MAX_GUEST_DOCS:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"Guest upload limit reached ({MAX_GUEST_DOCS} files max). "
                    "Please sign in or create an account to upload more documents."
                ),
            )
        existing_vecs = store["vectors"]
        if existing_vecs.size > 0 and existing_vecs.shape[1] == vectors.shape[1]:
            store["vectors"] = np.vstack([existing_vecs, vectors.astype(np.float32)])
            store["chunks"].extend(chunks)
        else:
            store["vectors"] = vectors.astype(np.float32)
            store["chunks"] = list(chunks)
        store["docs"].append(doc_meta)

    return doc_meta


@router.delete("/chat/guest/documents/{doc_id}")
def guest_delete_document(doc_id: int, guest_id: str) -> dict[str, object]:
    """Remove a temporary in-memory document from a guest session."""
    with _guest_lock:
        store = _guest_stores.get(guest_id)
        if not store:
            raise HTTPException(status_code=404, detail="Guest document not found.")
        before_docs = len(store["docs"])
        store["docs"] = [d for d in store["docs"] if d["id"] != doc_id]
        if len(store["docs"]) == before_docs:
            raise HTTPException(status_code=404, detail="Guest document not found.")

        keep_idx = [i for i, c in enumerate(store["chunks"]) if c.get("doc_id") != doc_id]
        removed = len(store["chunks"]) - len(keep_idx)
        store["chunks"] = [store["chunks"][i] for i in keep_idx]
        store["vectors"] = (
            store["vectors"][keep_idx]
            if keep_idx
            else np.empty((0, 0), dtype=np.float32)
        )
        store["last_used"] = time.monotonic()

    return {"deleted": True, "doc_id": doc_id, "removed_chunks": removed}


@router.post("/chat/guest", response_model=GuestChatResponse)
def guest_chat(payload: GuestChatRequest, request: Request) -> GuestChatResponse:
    """Stateless chat for guest users (supports up to 2 in-memory docs); nothing saved to DB."""
    client_ip = request.client.host if request.client else "unknown"
    chat_rate_limiter.check(f"guest:{client_ip}")

    total_start = time.perf_counter()
    query_text = payload.query.strip()
    if not query_text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query must not be empty.",
        )

    reset_context = _should_reset_context(query_text)
    if reset_context or _is_small_talk(query_text):
        history: list[tuple[str, str]] = []
    else:
        tail = payload.history[-settings.CHAT_HISTORY_TURNS :]
        history = [(t.user_query, t.bot_response) for t in tail]

    # Snapshot guest in-memory docs if present
    guest_docs: list[tuple[int, str]] = []
    chunks_snap: list[dict] = []
    vectors_snap = np.empty((0, 0), dtype=np.float32)
    if payload.guest_id and payload.use_rag and not _is_small_talk(query_text):
        with _guest_lock:
            store = _guest_stores.get(payload.guest_id)
            if store and store["chunks"] and store["vectors"].size > 0:
                store["last_used"] = time.monotonic()
                guest_docs = [(d["id"], d["filename"]) for d in reversed(store["docs"])]
                chunks_snap = list(store["chunks"])
                vectors_snap = store["vectors"].copy()

    filenames = [d[1] for d in guest_docs]
    latest_doc_id = guest_docs[0][0] if guest_docs else None
    has_prior_turns = len(history) > 0
    is_overview = _is_overview_query(query_text)
    named_doc_id = _match_doc_id_by_filename(query_text, guest_docs) if guest_docs else None
    target_doc_id = named_doc_id if named_doc_id is not None else latest_doc_id
    explicit_doc_ref = bool(filenames) and (
        _mentions_documents(query_text) or named_doc_id is not None
    )

    should_try_rag = bool(chunks_snap) and _needs_rag(
        query_text,
        reset_context,
        filenames,
        has_prior_turns=has_prior_turns,
        last_turn_was_rag=False,
    )

    retrieval_ms = 0.0
    retrieved_sources: list[dict] = []
    if should_try_rag:
        t_ret = time.perf_counter()
        if is_overview and len(query_text.split()) <= 8:
            retrieved_sources = sample_overview_from_chunks(
                chunks_snap, doc_id=target_doc_id, max_chunks=4
            )
        else:
            try:
                retrieved_sources = _cosine_search_arrays(chunks_snap, vectors_snap, query_text)
            except EmbeddingError as exc:
                raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
            if not retrieved_sources and is_overview:
                retrieved_sources = sample_overview_from_chunks(
                    chunks_snap, doc_id=target_doc_id, max_chunks=4
                )
        retrieval_ms = round((time.perf_counter() - t_ret) * 1000.0, 2)

    use_rag_mode = should_try_rag and (bool(retrieved_sources) or explicit_doc_ref)
    mode: Literal["rag", "general"] = "rag" if use_rag_mode else "general"

    device_datetime = _resolve_device_datetime(query_text, payload.client_datetime)
    profile_ctx = (
        _build_user_profile_context(None)
        if _needs_profile_context(query_text, None, history)
        else None
    )

    try:
        llm_result = generate_answer(
            query=query_text,
            history=history,
            sources=retrieved_sources,
            use_rag_prompt=use_rag_mode,
            current_datetime=device_datetime,
            user_profile_context=profile_ctx,
        )
    except LLMCallError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    public_sources = [
        {
            "document_name": src["document_name"],
            "page": src["page"],
            "score": src["score"],
            "excerpt": src["excerpt"],
        }
        for src in retrieved_sources
    ]

    total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)
    return GuestChatResponse(
        answer=llm_result["answer"],
        mode=mode,
        sources=[SourceItem.model_validate(s) for s in public_sources],
        latency=LatencyInfo(
            retrieval_ms=retrieval_ms,
            llm_ms=llm_result["llm_ms"],
            total_latency_ms=total_ms,
            prompt_tokens=llm_result["prompt_tokens"],
            response_tokens=llm_result["response_tokens"],
        ),
    )


def _sse_event(event_type: str, data: dict) -> str:
    return f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/chat/guest/stream")
def guest_chat_stream(payload: GuestChatRequest, request: Request):
    """SSE token-streaming chat for guests (in-memory 2-file RAG, zero DB persistence)."""
    client_ip = request.client.host if request.client else "unknown"
    chat_rate_limiter.check(f"guest:{client_ip}")

    total_start = time.perf_counter()
    query_text = payload.query.strip()
    if not query_text:
        raise HTTPException(status_code=400, detail="Query must not be empty.")

    reset_context = _should_reset_context(query_text)
    if reset_context or _is_small_talk(query_text):
        history: list[tuple[str, str]] = []
    else:
        tail = payload.history[-settings.CHAT_HISTORY_TURNS :]
        history = [(t.user_query, t.bot_response) for t in tail]

    guest_docs: list[tuple[int, str]] = []
    chunks_snap: list[dict] = []
    vectors_snap = np.empty((0, 0), dtype=np.float32)
    attached_set: set[int] | None = (
        set(payload.attached_doc_ids) if payload.attached_doc_ids is not None else None
    )
    skip_rag_due_to_empty_attach = attached_set is not None and len(attached_set) == 0

    if (
        payload.guest_id
        and payload.use_rag
        and not skip_rag_due_to_empty_attach
        and not _is_small_talk(query_text)
    ):
        with _guest_lock:
            store = _guest_stores.get(payload.guest_id)
            if store and store["chunks"] and store["vectors"].size > 0:
                store["last_used"] = time.monotonic()
                all_docs = [(d["id"], d["filename"]) for d in reversed(store["docs"])]
                if attached_set is not None:
                    guest_docs = [d for d in all_docs if d[0] in attached_set]
                    keep = [i for i, c in enumerate(store["chunks"]) if c.get("doc_id") in attached_set]
                    chunks_snap = [store["chunks"][i] for i in keep]
                    vectors_snap = (
                        store["vectors"][keep].copy() if keep else np.empty((0, 0), dtype=np.float32)
                    )
                else:
                    guest_docs = all_docs
                    chunks_snap = list(store["chunks"])
                    vectors_snap = store["vectors"].copy()

    filenames = [d[1] for d in guest_docs]
    latest_doc_id = guest_docs[0][0] if guest_docs else None
    is_overview = _is_overview_query(query_text)
    named_doc_id = _match_doc_id_by_filename(query_text, guest_docs) if guest_docs else None
    target_doc_id = named_doc_id if named_doc_id is not None else latest_doc_id
    explicit_doc_ref = bool(filenames) and (
        bool(attached_set) or _mentions_documents(query_text) or named_doc_id is not None
    )
    # When user explicitly attached doc(s) to this prompt, always use RAG on those docs
    should_try_rag = bool(chunks_snap) and (
        bool(attached_set)
        or _needs_rag(
            query_text,
            reset_context,
            filenames,
            has_prior_turns=len(history) > 0,
            last_turn_was_rag=False,
        )
    )

    retrieval_ms = 0.0
    retrieved_sources: list[dict] = []
    if should_try_rag:
        t_ret = time.perf_counter()
        if is_overview and len(query_text.split()) <= 8:
            retrieved_sources = sample_overview_from_chunks(
                chunks_snap, doc_id=target_doc_id, max_chunks=4
            )
        else:
            try:
                retrieved_sources = _cosine_search_arrays(
                    chunks_snap, vectors_snap, query_text, doc_ids=attached_set
                )
            except EmbeddingError as exc:
                raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
            if not retrieved_sources and (is_overview or bool(attached_set)):
                retrieved_sources = sample_overview_from_chunks(
                    chunks_snap, doc_id=target_doc_id, max_chunks=4
                )
        retrieval_ms = round((time.perf_counter() - t_ret) * 1000.0, 2)

    use_rag_mode = should_try_rag and (bool(retrieved_sources) or explicit_doc_ref)
    mode: Literal["rag", "general"] = "rag" if use_rag_mode else "general"
    public_sources = [
        {
            "document_name": src["document_name"],
            "page": src["page"],
            "score": src["score"],
            "excerpt": src["excerpt"],
        }
        for src in retrieved_sources
    ]
    device_datetime = _resolve_device_datetime(query_text, payload.client_datetime)
    profile_ctx = (
        _build_user_profile_context(None)
        if _needs_profile_context(query_text, None, history)
        else None
    )

    def event_stream():
        yield _sse_event(
            "meta",
            {
                "mode": mode,
                "sources": public_sources,
                "retrieval_ms": retrieval_ms,
            },
        )
        try:
            for item in generate_answer_stream(
                query=query_text,
                history=history,
                sources=retrieved_sources,
                use_rag_prompt=use_rag_mode,
                current_datetime=device_datetime,
                user_profile_context=profile_ctx,
            ):
                if item["type"] == "token":
                    yield _sse_event("token", {"text": item["text"]})
                elif item["type"] == "done":
                    total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)
                    yield _sse_event(
                        "done",
                        {
                            "answer": item["answer"],
                            "mode": mode,
                            "sources": public_sources,
                            "latency": {
                                "retrieval_ms": retrieval_ms,
                                "llm_ms": item["llm_ms"],
                                "total_latency_ms": total_ms,
                                "prompt_tokens": item["prompt_tokens"],
                                "response_tokens": item["response_tokens"],
                            },
                        },
                    )
        except LLMCallError as exc:
            yield _sse_event("error", {"detail": exc.message, "status": exc.status_code})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/chat/stream")
def chat_stream(
    payload: ChatRequest,
    current_user: User = Depends(enforce_chat_rate_limit),
    db: Session = Depends(get_db),
):
    """SSE token-streaming chat for authenticated users with full SQL persistence."""
    total_start = time.perf_counter()
    query_text = payload.query.strip()
    if not query_text:
        raise HTTPException(status_code=400, detail="Query must not be empty.")

    if payload.session_id is not None:
        session = db.scalar(
            select(ChatSession).where(
                ChatSession.id == payload.session_id,
                ChatSession.user_id == current_user.id,
            )
        )
        if session is None:
            raise HTTPException(status_code=404, detail="Chat session not found.")
    else:
        title = query_text[:50].strip() or "New Chat"
        session = ChatSession(user_id=current_user.id, title=title)
        db.add(session)
        db.commit()
        db.refresh(session)

    reset_context = _should_reset_context(query_text)
    if reset_context:
        recent_turns = []
        history = []
    else:
        recent_turns = db.scalars(
            select(QueryLog)
            .where(QueryLog.session_id == session.id, QueryLog.user_id == current_user.id)
            .order_by(QueryLog.created_at.desc(), QueryLog.id.desc())
            .limit(settings.CHAT_HISTORY_TURNS)
        ).all()
        history = (
            []
            if _is_small_talk(query_text)
            else [(turn.user_query, turn.bot_response) for turn in reversed(recent_turns)]
        )

    user_docs: list[tuple[int, str]] = []
    filenames: list[str] = []
    latest_doc_id: int | None = None
    has_vectors = False
    attached_set: set[int] | None = (
        set(payload.attached_doc_ids) if payload.attached_doc_ids is not None else None
    )
    skip_rag_due_to_empty_attach = attached_set is not None and len(attached_set) == 0

    if payload.use_rag and not skip_rag_due_to_empty_attach and not _is_small_talk(query_text):
        has_vectors = has_indexed_vectors(current_user.id)
        if has_vectors:
            rows = db.execute(
                select(Document.id, Document.filename)
                .where(Document.user_id == current_user.id)
                .order_by(Document.uploaded_at.desc(), Document.id.desc())
            ).all()
            if attached_set is not None:
                rows = [r for r in rows if r[0] in attached_set]
            if rows:
                user_docs = [(r[0], r[1]) for r in rows]
                latest_doc_id = user_docs[0][0]
                filenames = [r[1] for r in user_docs]

    has_prior_turns = len(recent_turns) > 0
    last_turn_was_rag = bool(recent_turns and recent_turns[0].mode == "rag")
    is_overview = _is_overview_query(query_text)
    named_doc_id = _match_doc_id_by_filename(query_text, user_docs) if user_docs else None
    target_doc_id = named_doc_id if named_doc_id is not None else latest_doc_id
    explicit_doc_ref = bool(filenames) and (
        bool(attached_set) or _mentions_documents(query_text) or named_doc_id is not None
    )
    # When user explicitly attached doc(s) to this prompt, run RAG strictly on them
    should_try_rag = bool(user_docs) and (
        bool(attached_set)
        or _needs_rag(
            query_text,
            reset_context,
            filenames,
            has_prior_turns=has_prior_turns,
            last_turn_was_rag=last_turn_was_rag,
        )
    )

    retrieval_ms = 0.0
    retrieved_sources: list[dict] = []
    if should_try_rag:
        t_ret = time.perf_counter()
        if is_overview and len(query_text.split()) <= 8:
            retrieved_sources = get_overview_chunks(
                current_user.id, doc_id=target_doc_id, max_chunks=4
            )
        else:
            try:
                retrieved_sources = search_similar(
                    current_user.id, query_text, doc_ids=attached_set
                )
            except EmbeddingError as exc:
                retrieval_ms = (time.perf_counter() - t_ret) * 1000.0
                total_ms = (time.perf_counter() - total_start) * 1000.0
                _record_failed_latency(
                    db, current_user.id, retrieval_ms, 0.0, total_ms, exc.status_code, str(exc)
                )
                raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
            if not retrieved_sources and (is_overview or bool(attached_set)):
                retrieved_sources = get_overview_chunks(
                    current_user.id, doc_id=target_doc_id, max_chunks=4
                )
        retrieval_ms = round((time.perf_counter() - t_ret) * 1000.0, 2)

    use_rag_mode = should_try_rag and (bool(retrieved_sources) or explicit_doc_ref)
    mode: Literal["rag", "general"] = "rag" if use_rag_mode else "general"
    public_sources = [
        {
            "document_name": src["document_name"],
            "page": src["page"],
            "score": src["score"],
            "excerpt": src["excerpt"],
        }
        for src in retrieved_sources
    ]
    device_datetime = _resolve_device_datetime(query_text, payload.client_datetime)
    profile_ctx = (
        _build_user_profile_context(current_user)
        if _needs_profile_context(query_text, current_user, history)
        else None
    )

    session_id_val = session.id
    user_id_val = current_user.id
    should_retitle = (not recent_turns) and (session.title == "New Chat")

    def event_stream():
        yield _sse_event(
            "meta",
            {
                "session_id": session_id_val,
                "mode": mode,
                "sources": public_sources,
                "retrieval_ms": retrieval_ms,
            },
        )
        try:
            for item in generate_answer_stream(
                query=query_text,
                history=history,
                sources=retrieved_sources,
                use_rag_prompt=use_rag_mode,
                current_datetime=device_datetime,
                user_profile_context=profile_ctx,
            ):
                if item["type"] == "token":
                    yield _sse_event("token", {"text": item["text"]})
                elif item["type"] == "done":
                    total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)
                    from app.database import SessionLocal

                    with SessionLocal() as stream_db:
                        if should_retitle:
                            s_obj = stream_db.get(ChatSession, session_id_val)
                            if s_obj is not None and s_obj.title == "New Chat":
                                s_obj.title = query_text[:50].strip() or "New Chat"

                        ql = QueryLog(
                            session_id=session_id_val,
                            user_id=user_id_val,
                            user_query=query_text,
                            bot_response=item["answer"],
                            mode=mode,
                            sources_json=json.dumps(public_sources, ensure_ascii=False),
                            model_name=item["model_name"],
                        )
                        stream_db.add(ql)
                        stream_db.flush()

                        stream_db.add(
                            LatencyLog(
                                query_log_id=ql.id,
                                user_id=user_id_val,
                                retrieval_ms=retrieval_ms,
                                llm_ms=item["llm_ms"],
                                total_latency_ms=total_ms,
                                prompt_tokens=item["prompt_tokens"],
                                response_tokens=item["response_tokens"],
                                status_code=200,
                                error_message=None,
                            )
                        )
                        stream_db.commit()
                        ql_id = ql.id

                    yield _sse_event(
                        "done",
                        {
                            "session_id": session_id_val,
                            "query_log_id": ql_id,
                            "answer": item["answer"],
                            "mode": mode,
                            "sources": public_sources,
                            "latency": {
                                "retrieval_ms": retrieval_ms,
                                "llm_ms": item["llm_ms"],
                                "total_latency_ms": total_ms,
                                "prompt_tokens": item["prompt_tokens"],
                                "response_tokens": item["response_tokens"],
                            },
                        },
                    )
        except LLMCallError as exc:
            total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)
            from app.database import SessionLocal

            with SessionLocal() as err_db:
                _record_failed_latency(
                    err_db, user_id_val, retrieval_ms, exc.llm_ms, total_ms, exc.status_code, exc.message
                )
            yield _sse_event("error", {"detail": exc.message, "status": exc.status_code})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------- Chat ----------
@router.post("/chat", response_model=ChatResponse)
def chat(
    payload: ChatRequest,
    current_user: User = Depends(enforce_chat_rate_limit),
    db: Session = Depends(get_db),
) -> ChatResponse:
    total_start = time.perf_counter()
    query_text = payload.query.strip()
    if not query_text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query must not be empty.",
        )

    # Resolve or auto-create session
    if payload.session_id is not None:
        session = db.scalar(
            select(ChatSession).where(
                ChatSession.id == payload.session_id,
                ChatSession.user_id == current_user.id,
            )
        )
        if session is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Chat session not found.",
            )
    else:
        title = query_text[:50].strip() or "New Chat"
        session = ChatSession(user_id=current_user.id, title=title)
        db.add(session)
        db.commit()
        db.refresh(session)

    # Detect explicit "forget above / ignore previous" reset requests
    reset_context = _should_reset_context(query_text)

    # Fetch last N turns for multi-turn memory unless user asked to forget them
    if reset_context:
        recent_turns = []
        history = []
    else:
        recent_turns = db.scalars(
            select(QueryLog)
            .where(QueryLog.session_id == session.id, QueryLog.user_id == current_user.id)
            .order_by(QueryLog.created_at.desc(), QueryLog.id.desc())
            .limit(settings.CHAT_HISTORY_TURNS)
        ).all()
        history = [(turn.user_query, turn.bot_response) for turn in reversed(recent_turns)]

    # Strict on-demand RAG gating: only run local Ollama embeddings when clearly necessary
    user_docs: list[tuple[int, str]] = []
    filenames: list[str] = []
    latest_doc_id: int | None = None
    has_vectors = False
    if payload.use_rag and not _is_small_talk(query_text):
        has_vectors = has_indexed_vectors(current_user.id)
        if has_vectors:
            rows = db.execute(
                select(Document.id, Document.filename)
                .where(Document.user_id == current_user.id)
                .order_by(Document.uploaded_at.desc(), Document.id.desc())
            ).all()
            if rows:
                user_docs = [(r[0], r[1]) for r in rows]
                latest_doc_id = user_docs[0][0]
                filenames = [r[1] for r in user_docs]

    has_prior_turns = len(recent_turns) > 0
    last_turn_was_rag = bool(recent_turns and recent_turns[0].mode == "rag")
    is_overview = _is_overview_query(query_text)
    named_doc_id = _match_doc_id_by_filename(query_text, user_docs) if user_docs else None
    target_doc_id = named_doc_id if named_doc_id is not None else latest_doc_id

    explicit_doc_ref = bool(filenames) and (
        _mentions_documents(query_text) or named_doc_id is not None
    )
    should_try_rag = has_vectors and _needs_rag(
        query_text,
        reset_context,
        filenames,
        has_prior_turns=has_prior_turns,
        last_turn_was_rag=last_turn_was_rag,
    )

    retrieval_ms = 0.0
    retrieved_sources: list[dict] = []

    if should_try_rag:
        t_ret = time.perf_counter()
        # For broad "explain in short" / "summarize" / "overview" queries, sample evenly
        # across the target document (named file if specified, otherwise latest upload).
        if is_overview and len(query_text.split()) <= 8:
            retrieved_sources = get_overview_chunks(
                current_user.id, doc_id=target_doc_id, max_chunks=4
            )
        else:
            try:
                retrieved_sources = search_similar(current_user.id, query_text)
            except EmbeddingError as exc:
                retrieval_ms = (time.perf_counter() - t_ret) * 1000.0
                total_ms = (time.perf_counter() - total_start) * 1000.0
                _record_failed_latency(
                    db, current_user.id, retrieval_ms, 0.0, total_ms, exc.status_code, str(exc)
                )
                raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
            if not retrieved_sources and is_overview:
                retrieved_sources = get_overview_chunks(
                    current_user.id, doc_id=target_doc_id, max_chunks=4
                )
        retrieval_ms = round((time.perf_counter() - t_ret) * 1000.0, 2)

    # Stay in RAG mode only if relevant excerpts matched OR the user explicitly named a document
    use_rag_mode = should_try_rag and (bool(retrieved_sources) or explicit_doc_ref)
    mode: Literal["rag", "general"] = "rag" if use_rag_mode else "general"

    # Resolve device date/time (fallback to server local clock if omitted by API caller)
    device_datetime = _resolve_device_datetime(query_text, payload.client_datetime)
    profile_ctx = (
        _build_user_profile_context(current_user)
        if _needs_profile_context(query_text, current_user, history)
        else None
    )

    # Call local Ollama LLM
    try:
        llm_result = generate_answer(
            query=query_text,
            history=history,
            sources=retrieved_sources,
            use_rag_prompt=use_rag_mode,
            current_datetime=device_datetime,
            user_profile_context=profile_ctx,
        )
    except LLMCallError as exc:
        total_ms = (time.perf_counter() - total_start) * 1000.0
        _record_failed_latency(
            db, current_user.id, retrieval_ms, exc.llm_ms, total_ms, exc.status_code, exc.message
        )
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)

    public_sources = [
        {
            "document_name": src["document_name"],
            "page": src["page"],
            "score": src["score"],
            "excerpt": src["excerpt"],
        }
        for src in retrieved_sources
    ]

    # Update auto-titled "New Chat" session on first turn if user created it manually
    if not recent_turns and session.title == "New Chat":
        session.title = query_text[:50].strip() or "New Chat"

    query_log = QueryLog(
        session_id=session.id,
        user_id=current_user.id,
        user_query=query_text,
        bot_response=llm_result["answer"],
        mode=mode,
        sources_json=json.dumps(public_sources, ensure_ascii=False),
        model_name=llm_result["model_name"],
    )
    db.add(query_log)
    db.flush()

    latency_log = LatencyLog(
        query_log_id=query_log.id,
        user_id=current_user.id,
        retrieval_ms=retrieval_ms,
        llm_ms=llm_result["llm_ms"],
        total_latency_ms=total_ms,
        prompt_tokens=llm_result["prompt_tokens"],
        response_tokens=llm_result["response_tokens"],
        status_code=200,
        error_message=None,
    )
    db.add(latency_log)
    db.commit()
    db.refresh(query_log)

    return ChatResponse(
        session_id=session.id,
        query_log_id=query_log.id,
        answer=query_log.bot_response,
        mode=mode,
        sources=[SourceItem.model_validate(s) for s in public_sources],
        latency=LatencyInfo(
            retrieval_ms=retrieval_ms,
            llm_ms=llm_result["llm_ms"],
            total_latency_ms=total_ms,
            prompt_tokens=llm_result["prompt_tokens"],
            response_tokens=llm_result["response_tokens"],
        ),
    )

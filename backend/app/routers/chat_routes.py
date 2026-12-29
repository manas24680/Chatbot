"""Session management and RAG-aware multi-turn chat endpoints."""

from __future__ import annotations

import json
import re
import time
from datetime import datetime
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth import enforce_chat_rate_limit, get_current_user
from app.config import settings
from app.database import get_db
from app.llm import LLMCallError, generate_answer
from app.models import ChatSession, Document, LatencyLog, QueryLog, User, UserFeedback
from app.rag import (
    EmbeddingError,
    get_overview_chunks,
    has_indexed_vectors,
    search_similar,
)
from app.schemas import (
    ChatRequest,
    ChatResponse,
    FeedbackOut,
    LatencyInfo,
    MessageOut,
    SessionCreateRequest,
    SessionOut,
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
    r"what\s+(time|date|day|month|year)\s+(is\s+it|is\s+today)|"
    r"what'?s\s+(the\s+)?(time|date|day)|"
    r"today'?s\s+date|"
    r"date\s+and\s+time|time\s+and\s+date|"
    r"time\s+right\s+now|date\s+today"
    r")\b",
    re.IGNORECASE,
)


def _is_datetime_query(text: str) -> bool:
    return bool(_DATETIME_QUERY_RE.search(text))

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
    device_datetime = (payload.client_datetime or "").strip() or (
        datetime.now().astimezone().strftime("%A, %B %d, %Y, %I:%M:%S %p (%Z)")
    )

    # Call local Ollama LLM
    try:
        llm_result = generate_answer(
            query=query_text,
            history=history,
            sources=retrieved_sources,
            use_rag_prompt=use_rag_mode,
            current_datetime=device_datetime,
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

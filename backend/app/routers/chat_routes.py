"""Session management and RAG-aware multi-turn chat endpoints."""

from __future__ import annotations

import json
import logging
import re
import threading
import time

logger = logging.getLogger(__name__)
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
from app.llm import (
    LLMCallError,
    build_map_reduce_sources,
    generate_answer,
    generate_answer_stream,
    generate_sectioned_summary_stream,
    summarize_document_two_stage,
    verify_summary,
)
from app.models import ChatSession, Document, LatencyLog, QueryLog, User, UserFeedback
from app.rag import (
    DocumentExtractionError,
    EmbeddingError,
    _cosine_search_arrays,
    chunk_pages,
    embed_texts,
    extract_pages,
    extract_sections_from_chunks,
    extract_transcript_info_from_chunks,
    get_doc_sections,
    get_full_doc_pages,
    get_overview_chunks,
    get_transcript_info,
    has_indexed_vectors,
    load_parsed_document,
    sample_overview_from_chunks,
    search_similar,
    stitch_chunks_to_pages,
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


_DOC_INVENTORY_RE = re.compile(
    r"\b("
    r"how\s+many\s+(?:\w+\s+){0,2}(pdf|pdfs|txt|doc|docs|document|documents|file|files)|"
    r"(which|what|list|show|name)\s+(?:all\s+)?(?:the\s+|my\s+|total\s+|saved\s+|uploaded\s+|remaining\s+)*(pdf|pdfs|txt|doc|docs|document|documents|file|files)(?:\s+(i|have\s+i|are|were|did\s+i))?\s*(upload|uploaded|saved|have|there|exist|left|remaining)?|"
    r"(total\s+)?(count|number)\s+of\s+(?:\w+\s+){0,2}(pdf|pdfs|txt|doc|docs|document|documents|file|files)|"
    r"(first|second|third|previous|earlier|other|another|last)\s+(pdf|doc|document|file|one)|"
    r"(all|my)\s+(uploaded|saved|remaining)\s+(pdf|pdfs|txt|doc|docs|document|documents|file|files)"
    r")\b",
    re.IGNORECASE,
)

_INVENTORY_FOLLOWUP_RE = re.compile(
    r"^\s*(and\s+|now\s+)?(tell(\s+(me|again))?|check(\s+again)?|recheck|count(\s+again)?|update|what\s+now|before\s+that|before\s+this|earlier(\s+one)?|after\s+that|what\s+else|any\s+other(s)?|the\s+other\s+one|the\s+first\s+one|the\s+previous\s+one|which\s+ones?|\s*now\s*)[?.! ]*$",
    re.IGNORECASE,
)


def _is_doc_inventory_query(text: str) -> bool:
    return bool(_DOC_INVENTORY_RE.search(text))


def _needs_doc_inventory(text: str, history: list[tuple[str, str]] | None = None) -> bool:
    if _is_doc_inventory_query(text):
        return True
    if (
        history
        and (_is_doc_inventory_query(history[-1][0]) or _INVENTORY_FOLLOWUP_RE.match(history[-1][0]))
        and _INVENTORY_FOLLOWUP_RE.match(text)
    ):
        return True
    return False


def _is_pure_inventory_query(text: str, history: list[tuple[str, str]] | None = None) -> bool:
    """True when asking strictly about file count/list/order (no content retrieval needed)."""
    if re.search(
        r"\b(how\s+many\s+(?:\w+\s+){0,2}(pdf|pdfs|txt|doc|docs|document|documents|file|files)|"
        r"(total\s+)?(count|number)\s+of\s+(?:\w+\s+){0,2}(pdf|pdfs|txt|doc|docs|document|documents|file|files)|"
        r"list\s+(?:all\s+)?(?:the\s+|my\s+|saved\s+|uploaded\s+)*(files?|pdfs?|docs?|documents?)|"
        r"which\s+(files?|pdfs?|docs?|documents?)\s+(have\s+i|i\s+have|did\s+i|are))\b",
        text,
        re.IGNORECASE,
    ):
        return True
    if (
        history
        and (_is_doc_inventory_query(history[-1][0]) or _INVENTORY_FOLLOWUP_RE.match(history[-1][0]))
        and _INVENTORY_FOLLOWUP_RE.match(text)
    ):
        return True
    return False


def _format_inventory_answer(docs_oldest_first: list[tuple[int, str, int]], query_text: str) -> str:
    """Build an exact, zero-hallucination answer directly from DB/RAM document inventory."""
    count = len(docs_oldest_first)
    if count == 0:
        return "You currently have **0** saved documents."

    # Handle "and before that?" / "earlier?" / "first one?" directly
    if re.search(r"\b(before\s+that|before\s+this|earlier|previous\s+one|first\s+one)\b", query_text, re.IGNORECASE):
        if count == 1:
            _id, fn, ch = docs_oldest_first[0]
            ext = Path(fn).suffix.lstrip(".").upper() or "FILE"
            return (
                f"There are no earlier documents before **{fn}** ({ext}, {ch} chunk{'s' if ch != 1 else ''}). "
                "You currently have **1** saved document."
            )
        earlier = docs_oldest_first[:-1]
        lines = [
            f"Before the latest upload (**{docs_oldest_first[-1][1]}**), you uploaded "
            f"**{len(earlier)}** document{'s' if len(earlier) != 1 else ''} (oldest to newest):",
            "",
        ]
        for i, (_id, fn, ch) in enumerate(earlier, start=1):
            ext = Path(fn).suffix.lstrip(".").upper() or "FILE"
            lines.append(f"{i}. **{fn}** ({ext}, {ch} chunk{'s' if ch != 1 else ''})")
        return "\n".join(lines)

    header = (
        f"You currently have **{count}** saved document:"
        if count == 1
        else f"You currently have **{count}** saved documents (oldest to newest):"
    )
    lines = [header, ""]
    for i, (_id, fn, ch) in enumerate(docs_oldest_first, start=1):
        ext = Path(fn).suffix.lstrip(".").upper() or "FILE"
        lines.append(f"{i}. **{fn}** ({ext}, {ch} chunk{'s' if ch != 1 else ''})")
    return "\n".join(lines)


def _build_doc_inventory_context(docs_oldest_first: list[tuple[int, str, int]]) -> str:
    """Format all saved documents (id, filename, chunk_count) oldest -> newest."""
    if not docs_oldest_first:
        return "0 saved documents (no PDF/TXT files uploaded yet)."
    lines = [
        f"Total saved documents: {len(docs_oldest_first)} (ordered oldest to newest):"
    ]
    for i, (_doc_id, filename, chunks) in enumerate(docs_oldest_first, start=1):
        ext = Path(filename).suffix.lstrip(".").upper() or "FILE"
        lines.append(f"{i}. {filename} ({ext}, {chunks} chunk{'s' if chunks != 1 else ''})")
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
    for doc_id, name in user_docs:
        lower_name = name.lower()
        stem = re.sub(r"\.[^.]+$", "", lower_name).strip()
        if lower_name in lower_text or (len(stem) >= 4 and stem in lower_text):
            return doc_id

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
    r"(please\s+|can\s+you\s+)?(explain|describe|summarize|summarise|sum\s+up|review|analyze|break\s+down)"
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

_FULL_SUMMARY_RE = re.compile(
    r"\b("
    r"summarize|summarise|summary|overview|tl;?dr|gist|analy[sz]e|analysis|"
    r"key\s+(points|takeaways)|main\s+(points|takeaways)|highlights|"
    r"unit[\s-]+by[\s-]+unit|chapter[\s-]+by[\s-]+chapter|"
    r"all\s+(units|chapters|pages|sections|topics)|"
    r"(entire|whole)\s+(doc|document|pdf|file|paper|report|notes|transcript)|"
    r"(explain|describe|review|analy[sz]e|break\s+down|tell\s+me\s+about)\s+(?:\w+\s+){0,3}(doc|document|pdf|file|paper|report|notes|resume|cv|transcript)|"
    r"(explain|describe|review|analy[sz]e|break\s+down)\s+(this|it|that)\b|"
    r"(explain|describe|analy[sz]e)\s+(in\s+)?(short|brief|detail|details)|"
    r"what\s+is\s+in\s+(?:\w+\s+){0,2}(doc|document|pdf|file|paper|report|notes|transcript)|"
    r"what\s+does\s+(?:\w+\s+){0,2}(doc|document|pdf|file|paper|report|notes|transcript)\s+(cover|say|contain)"
    r")\b",
    re.IGNORECASE,
)


def _is_overview_query(text: str) -> bool:
    return bool(_SUMMARY_OR_EXPLAIN_RE.search(text) or _FULL_SUMMARY_RE.search(text))


_DETAIL_QUERY_RE = re.compile(
    r"\b(in\s+detail|details|detailed|elaborate|deep\s+dive|thorough(ly)?|comprehensive|go\s+deeper|tell\s+me\s+more|full\s+explanation|step\s+by\s+step)\b",
    re.IGNORECASE,
)

_SHORT_QUERY_RE = re.compile(
    r"\b(in\s+short|shortly|short\s+(answer|summary|note|notes)|tldr|tl;dr|one\s+(line|sentence)|1\s+(line|sentence)|two\s+lines?|2\s+lines?|concise(ly)?|quick(ly)?|gist)\b",
    re.IGNORECASE,
)

_BRIEF_QUERY_RE = re.compile(
    r"\b(in\s+brief|brief(ly)?|overview|summary|summarize|summarise|sum\s+up|key\s+points|main\s+points|bullet\s+points|highlights)\b",
    re.IGNORECASE,
)


def _is_detail_query(text: str) -> bool:
    return bool(_DETAIL_QUERY_RE.search(text))


def _detect_answer_style(text: str) -> str:
    """Detect requested length/format strictly matching user intent."""
    if _DETAIL_QUERY_RE.search(text):
        return "detailed"
    if _SHORT_QUERY_RE.search(text):
        return "short"
    if _BRIEF_QUERY_RE.search(text):
        return "brief"
    return "default"


def _extract_recent_rag_doc_ids(
    recent_turns: list[QueryLog],
    user_docs: list[tuple[int, str]],
) -> set[int]:
    """Return doc_id(s) cited by the most recent RAG turn in this session."""
    if not recent_turns or not user_docs:
        return set()
    name_to_id = {name.lower(): doc_id for doc_id, name in user_docs}
    for turn in recent_turns:
        if turn.mode != "rag":
            continue
        try:
            items = json.loads(turn.sources_json or "[]")
        except Exception:
            continue
        found = {
            name_to_id[item["document_name"].lower()]
            for item in items
            if isinstance(item, dict)
            and isinstance(item.get("document_name"), str)
            and item["document_name"].lower() in name_to_id
        }
        if found:
            return found
    return set()


def _select_overview_doc_ids(
    named_doc_id: int | None,
    attached_set: set[int] | None,
    latest_doc_id: int | None,
) -> set[int] | None:
    """Pick the exact doc ID(s) to read in full for overview/summary prompts."""
    if named_doc_id is not None:
        return {named_doc_id}
    if attached_set:
        return set(attached_set)
    if latest_doc_id is not None:
        return {latest_doc_id}
    return None


def _build_overview_llm_query(query_text: str, used_map_reduce: bool) -> str:
    if used_map_reduce:
        return (
            f"{query_text}\n\n"
            "(Merge ALL partial page notes above into one deduplicated, accurate response "
            "keeping distinct companies and speakers strictly separate, exact numbers bound to "
            "their real nouns, corrected Q&A answers only, open questions, and closing action items. "
            "Cite exact [p. X] pages. Do NOT invent acronyms or external terms.)"
        )
    return (
        f"{query_text}\n\n"
        "(Cover ALL provided pages in order, keeping distinct companies and speakers separate, "
        "exact numbers bound to their real nouns, corrected Q&A answers only, open questions, "
        "and closing action items. Cite exact [p. X] pages. Do NOT invent acronyms or external terms.)"
    )


def _sum_optional_tokens(base: int | None, extra: int) -> int | None:
    if base is None and extra <= 0:
        return None
    return (base or 0) + extra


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
    if _is_overview_query(query_text) and (not has_prior_turns or last_turn_was_rag):
        return True
    # Inside an active document chat (immediately after a RAG turn), try cosine retrieval
    # on factual follow-up questions (e.g. "Who is the end customer?"). Unrelated general
    # questions (e.g. "how to make chai?") fall below RAG_MIN_SCORE and revert to general mode.
    if last_turn_was_rag and not _is_profile_query(query_text) and not _is_doc_inventory_query(query_text):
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
    doc_name_map = dict(guest_docs)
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
    use_map_reduce = False
    if should_try_rag:
        t_ret = time.perf_counter()
        if is_overview:
            overview_doc_ids = _select_overview_doc_ids(named_doc_id, None, latest_doc_id)
            retrieved_sources = stitch_chunks_to_pages(
                chunks_snap, doc_ids=overview_doc_ids, doc_name_map=doc_name_map
            )
            if not retrieved_sources:
                retrieved_sources = sample_overview_from_chunks(
                    chunks_snap, doc_id=target_doc_id, max_chunks=4
                )
            else:
                total_chars = sum(len(s.get("full_text", "")) for s in retrieved_sources)
                use_map_reduce = total_chars > settings.OVERVIEW_MAX_SINGLE_PASS_CHARS
        else:
            try:
                retrieved_sources = _cosine_search_arrays(chunks_snap, vectors_snap, query_text)
            except EmbeddingError as exc:
                raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        retrieval_ms = round((time.perf_counter() - t_ret) * 1000.0, 2)

    use_rag_mode = should_try_rag and (bool(retrieved_sources) or explicit_doc_ref)
    mode: Literal["rag", "general"] = "rag" if use_rag_mode else "general"

    device_datetime = _resolve_device_datetime(query_text, payload.client_datetime)
    profile_ctx = (
        _build_user_profile_context(None)
        if _needs_profile_context(query_text, None, history)
        else None
    )

    sources_for_llm = retrieved_sources
    extra_llm_ms = 0.0
    extra_pt = 0
    extra_rt = 0
    llm_query = (
        _build_overview_llm_query(query_text, use_map_reduce)
        if is_overview and retrieved_sources
        else query_text
    )

    try:
        if use_map_reduce:
            sources_for_llm, map_stats = build_map_reduce_sources(retrieved_sources)
            extra_llm_ms = map_stats["llm_ms"]
            extra_pt = map_stats["prompt_tokens"]
            extra_rt = map_stats["response_tokens"]

        llm_result = generate_answer(
            query=llm_query,
            history=[] if is_overview else history,
            sources=sources_for_llm,
            use_rag_prompt=use_rag_mode,
            current_datetime=device_datetime,
            user_profile_context=profile_ctx,
            is_overview_query=is_overview,
            answer_style=_detect_answer_style(query_text),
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
            llm_ms=round(llm_result["llm_ms"] + extra_llm_ms, 2),
            total_latency_ms=total_ms,
            prompt_tokens=_sum_optional_tokens(llm_result["prompt_tokens"], extra_pt),
            response_tokens=_sum_optional_tokens(llm_result["response_tokens"], extra_rt),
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
    all_guest_docs_inventory: list[tuple[int, str, int]] = []
    chunks_snap: list[dict] = []
    vectors_snap = np.empty((0, 0), dtype=np.float32)
    guest_last_doc_ids: set[int] = set()
    attached_set: set[int] | None = (
        set(payload.attached_doc_ids) if payload.attached_doc_ids is not None else None
    )
    has_explicit_attach = bool(attached_set)

    # Load guest RAM metadata whenever RAG is enabled so document follow-ups still work
    # after the one-shot chip clears. Normal non-document prompts stay gated out by _needs_rag().
    if payload.guest_id and not _is_small_talk(query_text):
        with _guest_lock:
            store = _guest_stores.get(payload.guest_id)
            if store and store["docs"]:
                store["last_used"] = time.monotonic()
                all_guest_docs_inventory = [
                    (d["id"], d["filename"], int(d.get("chunk_count", 0)))
                    for d in store["docs"]
                ]
                if payload.use_rag and store["chunks"] and store["vectors"].size > 0:
                    all_docs = [(d["id"], d["filename"]) for d in reversed(store["docs"])]
                    guest_last_doc_ids = set(store.get("last_doc_ids") or ())
                    if has_explicit_attach and attached_set is not None:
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

    wants_doc_inventory = _needs_doc_inventory(query_text, history)
    pure_inventory = _is_pure_inventory_query(query_text, history)
    doc_inventory_ctx = (
        _build_doc_inventory_context(all_guest_docs_inventory) if wants_doc_inventory else None
    )

    filenames = [d[1] for d in guest_docs]
    doc_name_map = dict(guest_docs)
    latest_doc_id = guest_docs[0][0] if guest_docs else None
    is_overview = _is_overview_query(query_text)
    is_detail = _is_detail_query(query_text)
    answer_style = _detect_answer_style(query_text)
    named_doc_id = _match_doc_id_by_filename(query_text, guest_docs) if guest_docs else None
    valid_last_ids = {d_id for d_id in guest_last_doc_ids if any(d[0] == d_id for d in guest_docs)}
    last_turn_was_rag = bool(valid_last_ids) and not reset_context
    search_doc_ids: set[int] | None = (
        attached_set
        if has_explicit_attach
        else ({named_doc_id} if named_doc_id is not None else (valid_last_ids if valid_last_ids and not reset_context else None))
    )
    target_doc_id = (
        named_doc_id
        if named_doc_id is not None
        else (next(iter(valid_last_ids)) if len(valid_last_ids) == 1 and not reset_context else latest_doc_id)
    )
    explicit_doc_ref = bool(filenames) and (
        has_explicit_attach or _mentions_documents(query_text) or named_doc_id is not None
    )
    should_try_rag = (not pure_inventory) and bool(chunks_snap) and (
        has_explicit_attach
        or _needs_rag(
            query_text,
            reset_context,
            filenames,
            has_prior_turns=len(history) > 0,
            last_turn_was_rag=last_turn_was_rag,
        )
    )

    retrieval_ms = 0.0
    retrieved_sources: list[dict] = []
    guest_doc_sections: dict | None = None
    guest_transcript_info: dict | None = None
    use_map_reduce = False
    if should_try_rag:
        t_ret = time.perf_counter()
        guest_transcript_info = extract_transcript_info_from_chunks(
            chunks_snap, doc_id=target_doc_id
        )
        if is_overview:
            guest_doc_sections = extract_sections_from_chunks(
                chunks_snap,
                doc_id=target_doc_id,
                max_section_chars=3200 if is_detail else (1000 if answer_style == "short" else 1800),
            )
            overview_doc_ids = _select_overview_doc_ids(
                named_doc_id,
                attached_set if has_explicit_attach else (valid_last_ids if valid_last_ids and not reset_context else None),
                latest_doc_id,
            )
            retrieved_sources = stitch_chunks_to_pages(
                chunks_snap, doc_ids=overview_doc_ids, doc_name_map=doc_name_map
            )
            if not retrieved_sources:
                retrieved_sources = sample_overview_from_chunks(
                    chunks_snap, doc_id=target_doc_id, max_chunks=4
                )
            elif not guest_doc_sections:
                total_chars = sum(len(s.get("full_text", "")) for s in retrieved_sources)
                use_map_reduce = total_chars > settings.OVERVIEW_MAX_SINGLE_PASS_CHARS
        else:
            try:
                retrieved_sources = _cosine_search_arrays(
                    chunks_snap, vectors_snap, query_text, doc_ids=search_doc_ids
                )
            except EmbeddingError as exc:
                raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
            if not retrieved_sources and has_explicit_attach:
                retrieved_sources = sample_overview_from_chunks(
                    chunks_snap, doc_id=target_doc_id, max_chunks=4
                )
        retrieval_ms = round((time.perf_counter() - t_ret) * 1000.0, 2)

    use_rag_mode = should_try_rag and (bool(retrieved_sources) or explicit_doc_ref)
    if payload.guest_id and (use_rag_mode or reset_context):
        with _guest_lock:
            store = _guest_stores.get(payload.guest_id)
            if store is not None:
                if reset_context and not use_rag_mode:
                    store["last_doc_ids"] = set()
                elif use_rag_mode:
                    if has_explicit_attach and attached_set is not None:
                        store["last_doc_ids"] = set(attached_set)
                    elif named_doc_id is not None:
                        store["last_doc_ids"] = {named_doc_id}
                    elif target_doc_id is not None:
                        store["last_doc_ids"] = {target_doc_id}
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
        sources_for_llm = retrieved_sources
        extra_llm_ms = 0.0
        extra_pt = 0
        extra_rt = 0
        llm_query = (
            _build_overview_llm_query(query_text, use_map_reduce)
            if is_overview and retrieved_sources and not guest_doc_sections
            else query_text
        )
        try:
            if pure_inventory:
                exact_answer = _format_inventory_answer(all_guest_docs_inventory, query_text)
                stream_iter = iter(
                    [
                        {"type": "token", "text": exact_answer},
                        {
                            "type": "done",
                            "answer": exact_answer,
                            "llm_ms": 0.0,
                            "prompt_tokens": 0,
                            "response_tokens": 0,
                            "model_name": "system-inventory",
                        },
                    ]
                )
            elif use_rag_mode and guest_doc_sections:
                stream_iter = generate_sectioned_summary_stream(
                    filename=guest_doc_sections["filename"],
                    total_pages=guest_doc_sections["total_pages"],
                    sections=guest_doc_sections["sections"],
                    is_detail=is_detail,
                    answer_style=answer_style,
                )
            else:
                if use_map_reduce:
                    sources_for_llm, map_stats = build_map_reduce_sources(retrieved_sources)
                    extra_llm_ms = map_stats["llm_ms"]
                    extra_pt = map_stats["prompt_tokens"]
                    extra_rt = map_stats["response_tokens"]
                stream_iter = generate_answer_stream(
                    query=llm_query,
                    history=[] if is_overview else history,
                    sources=sources_for_llm,
                    use_rag_prompt=use_rag_mode,
                    current_datetime=device_datetime,
                    user_profile_context=profile_ctx,
                    doc_inventory_context=doc_inventory_ctx,
                    transcript_info=guest_transcript_info,
                    is_overview_query=is_overview,
                    answer_style=answer_style,
                )

            for item in stream_iter:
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
                                "llm_ms": round(item["llm_ms"] + extra_llm_ms, 2),
                                "total_latency_ms": total_ms,
                                "prompt_tokens": _sum_optional_tokens(item["prompt_tokens"], extra_pt),
                                "response_tokens": _sum_optional_tokens(item["response_tokens"], extra_rt),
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
    all_user_docs_inventory: list[tuple[int, str, int]] = []
    filenames: list[str] = []
    latest_doc_id: int | None = None
    has_vectors = False
    attached_set: set[int] | None = (
        set(payload.attached_doc_ids) if payload.attached_doc_ids is not None else None
    )
    has_explicit_attach = bool(attached_set)
    wants_doc_inventory = _needs_doc_inventory(query_text, history)
    pure_inventory = _is_pure_inventory_query(query_text, history)

    if wants_doc_inventory:
        inv_rows = db.execute(
            select(Document.id, Document.filename, Document.chunk_count)
            .where(Document.user_id == current_user.id)
            .order_by(Document.uploaded_at.asc(), Document.id.asc())
        ).all()
        all_user_docs_inventory = [(r[0], r[1], int(r[2] or 0)) for r in inv_rows]

    doc_inventory_ctx = (
        _build_doc_inventory_context(all_user_docs_inventory) if wants_doc_inventory else None
    )

    # Check user's indexed document list whenever RAG is enabled so document follow-ups
    # still work after the one-shot chip clears. Normal prompts stay gated out by _needs_rag().
    if payload.use_rag and not pure_inventory and not _is_small_talk(query_text):
        has_vectors = has_indexed_vectors(current_user.id)
        if has_vectors:
            rows = db.execute(
                select(Document.id, Document.filename)
                .where(Document.user_id == current_user.id)
                .order_by(Document.uploaded_at.desc(), Document.id.desc())
            ).all()
            if has_explicit_attach and attached_set is not None:
                rows = [r for r in rows if r[0] in attached_set]
            if rows:
                user_docs = [(r[0], r[1]) for r in rows]
                latest_doc_id = user_docs[0][0]
                filenames = [r[1] for r in user_docs]

    doc_name_map = dict(user_docs)
    has_prior_turns = len(recent_turns) > 0
    recent_rag_doc_ids = (
        _extract_recent_rag_doc_ids(recent_turns, user_docs)
        if not has_explicit_attach and not reset_context
        else set()
    )
    last_turn_was_rag = bool(recent_turns and recent_turns[0].mode == "rag") or bool(
        recent_rag_doc_ids
    )
    is_overview = _is_overview_query(query_text)
    is_detail = _is_detail_query(query_text)
    answer_style = _detect_answer_style(query_text)
    named_doc_id = _match_doc_id_by_filename(query_text, user_docs) if user_docs else None
    search_doc_ids: set[int] | None = (
        attached_set
        if has_explicit_attach
        else ({named_doc_id} if named_doc_id is not None else (recent_rag_doc_ids or None))
    )
    target_doc_id = (
        named_doc_id
        if named_doc_id is not None
        else (next(iter(recent_rag_doc_ids)) if len(recent_rag_doc_ids) == 1 else latest_doc_id)
    )
    explicit_doc_ref = bool(filenames) and (
        has_explicit_attach or _mentions_documents(query_text) or named_doc_id is not None
    )
    should_try_rag = (not pure_inventory) and bool(user_docs) and (
        has_explicit_attach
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
    auth_doc_sections: dict | None = None
    auth_transcript_info: dict | None = None
    parsed_doc: dict | None = None
    use_map_reduce = False
    if should_try_rag:
        t_ret = time.perf_counter()
        auth_transcript_info = get_transcript_info(current_user.id, doc_id=target_doc_id)
        if is_overview:
            auth_doc_sections = get_doc_sections(
                current_user.id,
                doc_id=target_doc_id,
                max_section_chars=3200 if is_detail else (1000 if answer_style == "short" else 1800),
            )
            overview_doc_ids = _select_overview_doc_ids(
                named_doc_id,
                attached_set if has_explicit_attach else (recent_rag_doc_ids or None),
                latest_doc_id,
            )
            parsed_doc = (
                load_parsed_document(current_user.id, target_doc_id)
                if target_doc_id is not None and len(overview_doc_ids or set()) == 1
                else None
            )
            if parsed_doc and parsed_doc.get("pages"):
                retrieved_sources = [
                    {
                        "document_name": parsed_doc["filename"],
                        "page": int(p["page"]),
                        "total_pages": int(parsed_doc["total_pages"]),
                        "score": 1.0,
                        "excerpt": (p["text"][:317].rstrip() + "...") if len(p["text"]) > 320 else p["text"],
                        "full_text": p["text"],
                    }
                    for p in parsed_doc["pages"]
                ]
            else:
                retrieved_sources = get_full_doc_pages(
                    current_user.id, doc_ids=overview_doc_ids, doc_name_map=doc_name_map
                )
            if not retrieved_sources:
                retrieved_sources = get_overview_chunks(
                    current_user.id, doc_id=target_doc_id, max_chunks=4
                )
            elif not auth_doc_sections:
                total_chars = sum(len(s.get("full_text", "")) for s in retrieved_sources)
                use_map_reduce = total_chars > settings.OVERVIEW_MAX_SINGLE_PASS_CHARS
        else:
            try:
                retrieved_sources = search_similar(
                    current_user.id, query_text, doc_ids=search_doc_ids
                )
            except EmbeddingError as exc:
                retrieval_ms = (time.perf_counter() - t_ret) * 1000.0
                total_ms = (time.perf_counter() - total_start) * 1000.0
                _record_failed_latency(
                    db, current_user.id, retrieval_ms, 0.0, total_ms, exc.status_code, str(exc)
                )
                raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
            if not retrieved_sources and has_explicit_attach:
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
        sources_for_llm = retrieved_sources
        extra_llm_ms = 0.0
        extra_pt = 0
        extra_rt = 0
        llm_query = (
            _build_overview_llm_query(query_text, use_map_reduce)
            if is_overview and retrieved_sources and not auth_doc_sections
            else query_text
        )
        try:
            if pure_inventory:
                exact_answer = _format_inventory_answer(all_user_docs_inventory, query_text)
                stream_iter = iter(
                    [
                        {"type": "token", "text": exact_answer},
                        {
                            "type": "done",
                            "answer": exact_answer,
                            "llm_ms": 0.0,
                            "prompt_tokens": 0,
                            "response_tokens": 0,
                            "model_name": "system-inventory",
                        },
                    ]
                )
            elif use_rag_mode and auth_doc_sections:
                stream_iter = generate_sectioned_summary_stream(
                    filename=auth_doc_sections["filename"],
                    total_pages=auth_doc_sections["total_pages"],
                    sections=auth_doc_sections["sections"],
                    is_detail=is_detail,
                    answer_style=answer_style,
                )
            elif use_rag_mode and is_overview and parsed_doc is not None:
                ts_res = summarize_document_two_stage(parsed_doc, question=query_text)
                print(
                    f"[RAG_ROUTE] route=summarize_document doc_id={target_doc_id} "
                    f"filename={parsed_doc.get('filename')!r} doc_type={parsed_doc.get('doc_type')} "
                    f"history_excluded=True num_chunks={len(parsed_doc.get('pages', []))} "
                    f"prompt_eval_count={ts_res['prompt_tokens']} eval_count={ts_res['response_tokens']} "
                    f"latency_ms={ts_res['llm_ms']}",
                    flush=True,
                )
                stream_iter = iter(
                    [
                        {"type": "token", "text": ts_res["answer"]},
                        {
                            "type": "done",
                            "answer": ts_res["answer"],
                            "llm_ms": ts_res["llm_ms"],
                            "prompt_tokens": ts_res["prompt_tokens"],
                            "response_tokens": ts_res["response_tokens"],
                            "model_name": ts_res["model_name"],
                        },
                    ]
                )
            else:
                if use_map_reduce:
                    sources_for_llm, map_stats = build_map_reduce_sources(retrieved_sources)
                    extra_llm_ms = map_stats["llm_ms"]
                    extra_pt = map_stats["prompt_tokens"]
                    extra_rt = map_stats["response_tokens"]
                if (
                    settings.ENABLE_VERIFY_PASS
                    and use_rag_mode
                    and is_overview
                    and retrieved_sources
                    and not auth_doc_sections
                ):
                    draft_res = generate_answer(
                        query=llm_query,
                        history=[] if is_overview else history,
                        sources=sources_for_llm,
                        use_rag_prompt=True,
                        current_datetime=device_datetime,
                        user_profile_context=profile_ctx,
                        doc_inventory_context=doc_inventory_ctx,
                        transcript_info=auth_transcript_info,
                        is_overview_query=True,
                        answer_style=answer_style,
                    )
                    draft_text = draft_res["answer"]
                    logger.info(
                        "[ENABLE_VERIFY_PASS] Pre-verify draft pt=%s rt=%s llm_ms=%.2f:\n%s",
                        draft_res["prompt_tokens"],
                        draft_res["response_tokens"],
                        draft_res["llm_ms"],
                        draft_text,
                    )
                    verify_source = "\n\n".join(
                        f"--- [Page {s['page']} of {s.get('total_pages', len(retrieved_sources))}] ---\n"
                        f"{s.get('full_text') or s.get('excerpt', '')}"
                        for s in retrieved_sources
                    )
                    if auth_transcript_info:
                        verify_source = (
                            f"FILENAME: {auth_transcript_info.get('filename', '')}\n"
                            f"TOTAL_PAGES: {auth_transcript_info.get('total_pages', '')}\n"
                            f"HEADER: {auth_transcript_info.get('header', '')}\n"
                            f"DETECTED_SPEAKERS (speaking turns only; other non-speaking people may be named in the text): "
                            f"{', '.join(auth_transcript_info.get('speakers_summary') or auth_transcript_info.get('speakers') or [])}\n"
                            + (f"HEADER_DURATION: {auth_transcript_info['header_duration']}\n" if auth_transcript_info.get("header_duration") else "")
                            + (f"LAST_TIMESTAMP: {auth_transcript_info['last_timestamp']}\n" if auth_transcript_info.get("last_timestamp") else "")
                            + (f"TRANSCRIPT_GAP_NOTE: {auth_transcript_info['cutoff_warning']}\n" if auth_transcript_info.get("cutoff_warning") else "")
                            + f"\n{verify_source}"
                        )
                    v_res = verify_summary(verify_source, draft_text)
                    verified_text = v_res["content"]
                    extra_llm_ms += draft_res["llm_ms"]
                    extra_pt = (extra_pt or 0) + (draft_res["prompt_tokens"] or 0)
                    extra_rt = (extra_rt or 0) + (draft_res["response_tokens"] or 0)
                    stream_iter = iter(
                        [
                            {"type": "token", "text": verified_text},
                            {
                                "type": "done",
                                "answer": verified_text,
                                "llm_ms": v_res["llm_ms"],
                                "prompt_tokens": v_res["prompt_tokens"],
                                "response_tokens": v_res["response_tokens"],
                                "model_name": draft_res["model_name"],
                            },
                        ]
                    )
                else:
                    stream_iter = generate_answer_stream(
                        query=llm_query,
                        history=[] if is_overview else history,
                        sources=sources_for_llm,
                        use_rag_prompt=use_rag_mode,
                        current_datetime=device_datetime,
                        user_profile_context=profile_ctx,
                        doc_inventory_context=doc_inventory_ctx,
                        transcript_info=auth_transcript_info,
                        is_overview_query=is_overview,
                        answer_style=answer_style,
                    )

            for item in stream_iter:
                if item["type"] == "token":
                    yield _sse_event("token", {"text": item["text"]})
                elif item["type"] == "done":
                    total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)
                    final_llm_ms = round(item["llm_ms"] + extra_llm_ms, 2)
                    final_pt = _sum_optional_tokens(item["prompt_tokens"], extra_pt)
                    final_rt = _sum_optional_tokens(item["response_tokens"], extra_rt)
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
                                llm_ms=final_llm_ms,
                                total_latency_ms=total_ms,
                                prompt_tokens=final_pt,
                                response_tokens=final_rt,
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
                                "llm_ms": final_llm_ms,
                                "total_latency_ms": total_ms,
                                "prompt_tokens": final_pt,
                                "response_tokens": final_rt,
                            },
                        },
                    )
        except LLMCallError as exc:
            total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)
            from app.database import SessionLocal

            with SessionLocal() as err_db:
                _record_failed_latency(
                    err_db,
                    user_id_val,
                    retrieval_ms,
                    round(extra_llm_ms + exc.llm_ms, 2),
                    total_ms,
                    exc.status_code,
                    exc.message,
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
        history = [(turn.user_query, turn.bot_response) for turn in reversed(recent_turns)]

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

    doc_name_map = dict(user_docs)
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
    use_map_reduce = False

    if should_try_rag:
        t_ret = time.perf_counter()
        if is_overview:
            overview_doc_ids = _select_overview_doc_ids(named_doc_id, None, latest_doc_id)
            parsed_doc = (
                load_parsed_document(current_user.id, target_doc_id)
                if target_doc_id is not None and len(overview_doc_ids or set()) == 1
                else None
            )
            if parsed_doc and parsed_doc.get("pages"):
                retrieved_sources = [
                    {
                        "document_name": parsed_doc["filename"],
                        "page": int(p["page"]),
                        "total_pages": int(parsed_doc["total_pages"]),
                        "score": 1.0,
                        "excerpt": (p["text"][:317].rstrip() + "...") if len(p["text"]) > 320 else p["text"],
                        "full_text": p["text"],
                    }
                    for p in parsed_doc["pages"]
                ]
            else:
                retrieved_sources = get_full_doc_pages(
                    current_user.id, doc_ids=overview_doc_ids, doc_name_map=doc_name_map
                )
            if not retrieved_sources:
                retrieved_sources = get_overview_chunks(
                    current_user.id, doc_id=target_doc_id, max_chunks=4
                )
            else:
                total_chars = sum(len(s.get("full_text", "")) for s in retrieved_sources)
                use_map_reduce = total_chars > settings.OVERVIEW_MAX_SINGLE_PASS_CHARS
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
        retrieval_ms = round((time.perf_counter() - t_ret) * 1000.0, 2)

    use_rag_mode = should_try_rag and (bool(retrieved_sources) or explicit_doc_ref)
    mode: Literal["rag", "general"] = "rag" if use_rag_mode else "general"

    device_datetime = _resolve_device_datetime(query_text, payload.client_datetime)
    profile_ctx = (
        _build_user_profile_context(current_user)
        if _needs_profile_context(query_text, current_user, history)
        else None
    )

    sources_for_llm = retrieved_sources
    extra_llm_ms = 0.0
    extra_pt = 0
    extra_rt = 0
    llm_query = (
        _build_overview_llm_query(query_text, use_map_reduce)
        if is_overview and retrieved_sources
        else query_text
    )

    try:
        if use_map_reduce:
            sources_for_llm, map_stats = build_map_reduce_sources(retrieved_sources)
            extra_llm_ms = map_stats["llm_ms"]
            extra_pt = map_stats["prompt_tokens"]
            extra_rt = map_stats["response_tokens"]

        auth_transcript_info = get_transcript_info(current_user.id, doc_id=target_doc_id) if should_try_rag else None
        llm_result = generate_answer(
            query=llm_query,
            history=[] if is_overview else history,
            sources=sources_for_llm,
            use_rag_prompt=use_rag_mode,
            current_datetime=device_datetime,
            user_profile_context=profile_ctx,
            transcript_info=auth_transcript_info,
            is_overview_query=is_overview,
            answer_style=_detect_answer_style(query_text),
        )
    except LLMCallError as exc:
        total_ms = (time.perf_counter() - total_start) * 1000.0
        _record_failed_latency(
            db,
            current_user.id,
            retrieval_ms,
            round(extra_llm_ms + exc.llm_ms, 2),
            total_ms,
            exc.status_code,
            exc.message,
        )
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    total_ms = round((time.perf_counter() - total_start) * 1000.0, 2)
    final_llm_ms = round(llm_result["llm_ms"] + extra_llm_ms, 2)
    final_pt = _sum_optional_tokens(llm_result["prompt_tokens"], extra_pt)
    final_rt = _sum_optional_tokens(llm_result["response_tokens"], extra_rt)

    public_sources = [
        {
            "document_name": src["document_name"],
            "page": src["page"],
            "score": src["score"],
            "excerpt": src["excerpt"],
        }
        for src in retrieved_sources
    ]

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
        llm_ms=final_llm_ms,
        total_latency_ms=total_ms,
        prompt_tokens=final_pt,
        response_tokens=final_rt,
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
            llm_ms=final_llm_ms,
            total_latency_ms=total_ms,
            prompt_tokens=final_pt,
            response_tokens=final_rt,
        ),
    )
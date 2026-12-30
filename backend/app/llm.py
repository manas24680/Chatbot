"""Layer 4: Local Ollama chat wrapper with strict RAG/General prompts and telemetry."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Generator
from typing import Any

import requests

from app.config import settings

# Lightweight PII masking (emails + 10-digit phone numbers with optional country code)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+\d{1,3}[\s-]?)?(?:\d{10}|\d{3}[\s-]\d{3}[\s-]\d{4}|\d{5}[\s-]\d{5})(?!\d)"
)


def mask_pii(text: str) -> str:
    """Mask email addresses and 10-digit phone numbers in outgoing replies and logs."""
    if not text:
        return text
    masked = _EMAIL_RE.sub("[EMAIL_REDACTED]", text)
    masked = _PHONE_RE.sub("[PHONE_REDACTED]", masked)
    return masked

RAG_SYSTEM_PROMPT = (
    "You are a precise enterprise knowledge assistant. "
    "Focus strictly on the user's LATEST message—do NOT re-answer, reference, or carry over "
    "unrelated earlier topics from conversation history unless the latest message explicitly "
    "follows up on them (e.g., using 'it', 'that', or 'explain more'). "
    "If the user's latest message is a greeting, acknowledgment, or status update "
    "(such as 'hi', 'thanks', or 'I have uploaded a resume'), respond naturally and briefly—"
    "acknowledge it and ask how you can help with their documents next. "
    "For factual or document questions, answer using ONLY the provided document excerpts "
    "and cite the document filename and page number inline (e.g., [HR_Policy.pdf, Page 4]). "
    "If the excerpts do not contain enough information to answer a factual question, clearly "
    "state that the uploaded documents do not contain that information—never guess or fabricate facts."
)

GENERAL_SYSTEM_PROMPT = (
    "You are a helpful, accurate, and concise AI assistant. "
    "Answer only the user's latest message unless it directly follows up on prior context. "
    "Whenever you refer to any website, tool, or official resource, include a working clickable "
    "markdown link using its real full HTTPS URL (e.g., [GitHub](https://github.com)); "
    "never invent deep page paths you are not sure exist."
)

_MAX_PAST_ASSISTANT_CHARS = 450
_MAX_PAST_USER_CHARS = 300
_MAX_HISTORY_CHARS = 1600


def _trim_history(history: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Keep recent turns compact so CPU-local Ollama prompt eval stays fast."""
    if not history:
        return []
    kept: list[tuple[str, str]] = []
    total_chars = 0
    for past_user, past_bot in reversed(history):
        u = (past_user or "").strip()
        b = (past_bot or "").strip()
        if len(u) > _MAX_PAST_USER_CHARS:
            u = u[:_MAX_PAST_USER_CHARS].rstrip() + "..."
        if len(b) > _MAX_PAST_ASSISTANT_CHARS:
            b = b[:_MAX_PAST_ASSISTANT_CHARS].rstrip() + "..."
        turn_len = len(u) + len(b)
        if kept and total_chars + turn_len > _MAX_HISTORY_CHARS:
            break
        kept.append((u, b))
        total_chars += turn_len
    kept.reverse()
    return kept


class LLMCallError(Exception):
    """Structured error carrying HTTP status code and measured llm_ms."""

    def __init__(self, message: str, status_code: int = 502, llm_ms: float = 0.0):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.llm_ms = llm_ms


def _build_context_block(sources: list[dict[str, Any]]) -> str:
    if not sources:
        return "NO RELEVANT DOCUMENT EXCERPTS WERE FOUND FOR THIS QUESTION."
    blocks: list[str] = []
    for i, src in enumerate(sources, start=1):
        text = src.get("full_text") or src.get("excerpt", "")
        blocks.append(
            f"[Excerpt {i}] Source: {src['document_name']}, Page {src['page']} "
            f"(relevance: {src['score']:.2f})\n{text}"
        )
    return "\n\n".join(blocks)


def _build_messages(
    query: str,
    history: list[tuple[str, str]],
    sources: list[dict[str, Any]],
    use_rag_prompt: bool,
    current_datetime: str | None = None,
    user_profile_context: str | None = None,
) -> list[dict[str, str]]:
    system_instruction = RAG_SYSTEM_PROMPT if use_rag_prompt else GENERAL_SYSTEM_PROMPT
    if current_datetime:
        system_instruction = (
            f"{system_instruction} "
            f"The user's current local device date and time is: {current_datetime}. "
            "Whenever asked about today's date, current time, day, month, year, or user's age, "
            "answer directly and accurately using this exact timestamp."
        )
    if user_profile_context:
        system_instruction = (
            f"{system_instruction}\n\n"
            f"USER PROFILE FACTS (you DO have access to these):\n{user_profile_context}\n"
            "Rules:\n"
            "- Use ONLY these saved profile facts when answering questions about the user. "
            "Never say 'I don't have access to user data' for details listed above.\n"
            "- When asked 'what is my name?', answer with the user's Full Name (NOT Username). "
            "Only give the Username if specifically asked for username.\n"
            "- Treat matching gender terms equivalently (Male = boy/man, Female = girl/woman); "
            "if asked how you know, state that it is saved in their profile.\n"
            "- Do NOT guess or assume attributes from wording like 'bro'.\n"
            "- If the user asks for a personal detail listed as 'Not provided' or NOT listed above, "
            "reply plainly: \"I don't have that info yet.\""
        )
    messages: list[dict[str, str]] = [{"role": "system", "content": system_instruction}]

    for past_user_query, past_bot_response in _trim_history(history):
        messages.append({"role": "user", "content": past_user_query})
        messages.append({"role": "assistant", "content": past_bot_response})

    if use_rag_prompt:
        context_block = _build_context_block(sources)
        user_payload = (
            f"DOCUMENT EXCERPTS FOR THE LATEST MESSAGE:\n{context_block}\n\n"
            f"LATEST USER MESSAGE (respond only to this; ignore unrelated earlier topics):\n{query}"
        )
    else:
        user_payload = query

    messages.append({"role": "user", "content": user_payload})
    return messages


def _extract_token_counts(data: dict[str, Any]) -> tuple[int | None, int | None]:
    prompt_val = data.get("prompt_eval_count")
    resp_val = data.get("eval_count")
    try:
        prompt_tokens = int(prompt_val) if prompt_val is not None else None
    except (TypeError, ValueError):
        prompt_tokens = None
    try:
        response_tokens = int(resp_val) if resp_val is not None else None
    except (TypeError, ValueError):
        response_tokens = None
    return prompt_tokens, response_tokens


def generate_answer(
    query: str,
    history: list[tuple[str, str]],
    sources: list[dict[str, Any]],
    use_rag_prompt: bool,
    current_datetime: str | None = None,
    user_profile_context: str | None = None,
) -> dict[str, Any]:
    """Call local Ollama /api/chat and capture latency + token telemetry."""
    model_name = settings.OLLAMA_MODEL
    url = f"{settings.ollama_base_url}/api/chat"
    messages = _build_messages(
        query,
        history,
        sources,
        use_rag_prompt,
        current_datetime=current_datetime,
        user_profile_context=user_profile_context,
    )

    payload = {
        "model": model_name,
        "messages": messages,
        "stream": False,
        "keep_alive": settings.OLLAMA_KEEP_ALIVE,
        "options": {
            "temperature": 0.2 if use_rag_prompt else 0.7,
            "num_ctx": settings.OLLAMA_NUM_CTX,
        },
    }

    t0 = time.perf_counter()
    try:
        resp = requests.post(url, json=payload, timeout=settings.OLLAMA_TIMEOUT_SECONDS)
    except requests.ConnectionError as exc:
        llm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        raise LLMCallError(
            f"Cannot connect to Ollama at {settings.ollama_base_url}. "
            "Make sure Ollama is installed and running (ollama serve).",
            status_code=503,
            llm_ms=llm_ms,
        ) from exc
    except requests.Timeout as exc:
        llm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        raise LLMCallError(
            f"Ollama timed out after {settings.OLLAMA_TIMEOUT_SECONDS}s generating with '{model_name}'.",
            status_code=504,
            llm_ms=llm_ms,
        ) from exc
    except Exception as exc:
        llm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        raise LLMCallError(
            f"Unable to reach Ollama: {exc}",
            status_code=502,
            llm_ms=llm_ms,
        ) from exc

    llm_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if resp.status_code == 404:
        raise LLMCallError(
            f"Ollama model '{model_name}' is not downloaded yet. "
            f"Run: ollama pull {model_name}",
            status_code=503,
            llm_ms=llm_ms,
        )
    if resp.status_code != 200:
        detail = resp.text[:300]
        try:
            detail = resp.json().get("error", detail)
        except Exception:
            pass
        raise LLMCallError(
            f"Ollama error ({resp.status_code}): {detail}",
            status_code=502,
            llm_ms=llm_ms,
        )

    data = resp.json()
    answer = mask_pii(((data.get("message") or {}).get("content") or "").strip())
    if not answer:
        raise LLMCallError(
            "Ollama returned an empty response. Try rephrasing your question.",
            status_code=502,
            llm_ms=llm_ms,
        )

    prompt_tokens, response_tokens = _extract_token_counts(data)
    return {
        "answer": answer,
        "llm_ms": llm_ms,
        "prompt_tokens": prompt_tokens,
        "response_tokens": response_tokens,
        "model_name": data.get("model") or model_name,
    }


def generate_answer_stream(
    query: str,
    history: list[tuple[str, str]],
    sources: list[dict[str, Any]],
    use_rag_prompt: bool,
    current_datetime: str | None = None,
    user_profile_context: str | None = None,
) -> Generator[dict[str, Any], None, None]:
    """Stream tokens live from local Ollama /api/chat (stream=True).

    Yields dicts: {"type": "token", "text": str} and finally
    {"type": "done", "answer": str, "llm_ms": float, "prompt_tokens": int|None,
     "response_tokens": int|None, "model_name": str}.
    """
    model_name = settings.OLLAMA_MODEL
    url = f"{settings.ollama_base_url}/api/chat"
    messages = _build_messages(
        query,
        history,
        sources,
        use_rag_prompt,
        current_datetime=current_datetime,
        user_profile_context=user_profile_context,
    )

    payload = {
        "model": model_name,
        "messages": messages,
        "stream": True,
        "keep_alive": settings.OLLAMA_KEEP_ALIVE,
        "options": {
            "temperature": 0.2 if use_rag_prompt else 0.7,
            "num_ctx": settings.OLLAMA_NUM_CTX,
        },
    }

    t0 = time.perf_counter()
    parts: list[str] = []
    final_data: dict[str, Any] = {}

    try:
        with requests.post(
            url,
            json=payload,
            stream=True,
            timeout=settings.OLLAMA_TIMEOUT_SECONDS,
        ) as resp:
            if resp.status_code == 404:
                llm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                raise LLMCallError(
                    f"Ollama model '{model_name}' is not downloaded yet. "
                    f"Run: ollama pull {model_name}",
                    status_code=503,
                    llm_ms=llm_ms,
                )
            if resp.status_code != 200:
                llm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                detail = resp.text[:300]
                try:
                    detail = resp.json().get("error", detail)
                except Exception:
                    pass
                raise LLMCallError(
                    f"Ollama error ({resp.status_code}): {detail}",
                    status_code=502,
                    llm_ms=llm_ms,
                )

            pending = ""
            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                try:
                    chunk = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue
                if chunk.get("error"):
                    llm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    raise LLMCallError(
                        f"Ollama stream error: {chunk['error']}",
                        status_code=502,
                        llm_ms=llm_ms,
                    )
                token = (chunk.get("message") or {}).get("content") or ""
                if token:
                    parts.append(token)
                    pending += token
                    # Flush safely at whitespace/newline boundaries so emails & phone numbers
                    # split across tokens are masked cleanly before leaving the server.
                    if any(ch in token for ch in (" ", "\n", "\t")):
                        last_ws = max(
                            pending.rfind(" "),
                            pending.rfind("\n"),
                            pending.rfind("\t"),
                        )
                        flush_part = pending[: last_ws + 1]
                        pending = pending[last_ws + 1 :]
                        if flush_part:
                            yield {"type": "token", "text": mask_pii(flush_part)}
                if chunk.get("done"):
                    final_data = chunk
                    break
            if pending:
                yield {"type": "token", "text": mask_pii(pending)}
    except LLMCallError:
        raise
    except requests.ConnectionError as exc:
        llm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        raise LLMCallError(
            f"Cannot connect to Ollama at {settings.ollama_base_url}. "
            "Make sure Ollama is installed and running (ollama serve).",
            status_code=503,
            llm_ms=llm_ms,
        ) from exc
    except requests.Timeout as exc:
        llm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        raise LLMCallError(
            f"Ollama timed out after {settings.OLLAMA_TIMEOUT_SECONDS}s generating with '{model_name}'.",
            status_code=504,
            llm_ms=llm_ms,
        ) from exc
    except Exception as exc:
        llm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        raise LLMCallError(
            f"Unable to stream from Ollama: {exc}",
            status_code=502,
            llm_ms=llm_ms,
        ) from exc

    llm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    answer = mask_pii("".join(parts).strip())
    if not answer:
        raise LLMCallError(
            "Ollama returned an empty response. Try rephrasing your question.",
            status_code=502,
            llm_ms=llm_ms,
        )

    prompt_tokens, response_tokens = _extract_token_counts(final_data)
    yield {
        "type": "done",
        "answer": answer,
        "llm_ms": llm_ms,
        "prompt_tokens": prompt_tokens,
        "response_tokens": response_tokens,
        "model_name": final_data.get("model") or model_name,
    }

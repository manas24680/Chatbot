"""Layer 4: Local Ollama chat wrapper with strict RAG/General prompts and telemetry."""

from __future__ import annotations

import time
from typing import Any

import requests

from app.config import settings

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
    "Focus strictly on the user's latest message and only use earlier conversation history "
    "when the latest message directly follows up on it."
)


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
) -> list[dict[str, str]]:
    system_instruction = RAG_SYSTEM_PROMPT if use_rag_prompt else GENERAL_SYSTEM_PROMPT
    if current_datetime:
        system_instruction = (
            f"{system_instruction} "
            f"The user's current local device date and time is: {current_datetime}. "
            "Whenever asked about today's date, current time, day, month, or year, "
            "answer directly and accurately using this exact timestamp."
        )
    messages: list[dict[str, str]] = [{"role": "system", "content": system_instruction}]

    for past_user_query, past_bot_response in history:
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
) -> dict[str, Any]:
    """Call local Ollama /api/chat and capture latency + token telemetry."""
    model_name = settings.OLLAMA_MODEL
    url = f"{settings.ollama_base_url}/api/chat"
    messages = _build_messages(
        query, history, sources, use_rag_prompt, current_datetime=current_datetime
    )

    payload = {
        "model": model_name,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": 0.2 if use_rag_prompt else 0.7,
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
    answer = ((data.get("message") or {}).get("content") or "").strip()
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

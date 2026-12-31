"""Layer 4: Local Ollama chat wrapper with strict RAG/General prompts, map-reduce summaries, and telemetry."""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Generator
from typing import Any, Literal

import requests
from pydantic import BaseModel, Field

from app.config import settings

logger = logging.getLogger(__name__)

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
    doc_names: list[str] = []
    seen_names: set[str] = set()
    max_total_pages = 0
    for src in sources:
        name = str(src.get("document_name", "Unknown"))
        if name not in seen_names:
            seen_names.add(name)
            doc_names.append(name)
        tp = int(src.get("total_pages") or src.get("page") or 1)
        if tp > max_total_pages:
            max_total_pages = tp

    header = ""
    if len(doc_names) == 1 and max_total_pages > 0:
        header = (
            f"DOCUMENT: {doc_names[0]} ({max_total_pages} page"
            f"{'s' if max_total_pages != 1 else ''} total, {len(sources)} excerpts shown in order)\n\n"
        )

    blocks: list[str] = []
    for i, src in enumerate(sources, start=1):
        text = src.get("full_text") or src.get("excerpt", "")
        tp = int(src.get("total_pages") or max_total_pages or src.get("page") or 1)
        blocks.append(
            f"--- [Page {src['page']} of {tp}] ---\n"
            f"[Excerpt {i}] Source: {src['document_name']}, Page {src['page']} "
            f"(relevance: {src['score']:.2f})\n{text}"
        )
    return header + "\n\n".join(blocks)


def _build_messages(
    query: str,
    history: list[tuple[str, str]],
    sources: list[dict[str, Any]],
    use_rag_prompt: bool,
    current_datetime: str | None = None,
    user_profile_context: str | None = None,
    doc_inventory_context: str | None = None,
    transcript_info: dict[str, Any] | None = None,
    is_overview_query: bool = False,
    answer_style: str = "default",
) -> list[dict[str, str]]:
    system_instruction = RAG_SYSTEM_PROMPT if use_rag_prompt else GENERAL_SYSTEM_PROMPT
    if transcript_info:
        speakers_line = ", ".join(transcript_info.get("speakers_summary") or transcript_info.get("speakers") or [])
        duration_meta = ""
        if transcript_info.get("header_duration"):
            duration_meta += f"- Header Duration: {transcript_info['header_duration']}\n"
        if transcript_info.get("last_timestamp"):
            duration_meta += f"- Last Transcript Timestamp: {transcript_info['last_timestamp']}\n"
        if transcript_info.get("cutoff_warning"):
            duration_meta += f"- Cutoff Warning: {transcript_info['cutoff_warning']}\n"
        heading_rule = (
            "For meeting transcripts, output ALL FIVE top-level sections below in this exact order.\n"
            "Do NOT nest one section inside another, and do NOT skip any section (write 'Not specified in text.' if empty):\n\n"
            "### Meeting Details\n"
            "- File, exact title, date/time, header duration, last timestamp, and cutoff note (if shorter than header duration).\n\n"
            "### Participants & Companies\n"
            "- List every speaking participant with turn count and company.\n"
            "- List EVERY company mentioned separately (client, parent/group company, vendor, third-party SaaS/platform vendor) along with its role, office location, cloud account/provider, and systems mentioned [p. X].\n"
            "- Also list non-speaking people explicitly named in the text (e.g., assigned follow-ups).\n\n"
            "### Key Facts & Numbers\n"
            "- Extract EVERY concrete figure, currency/cost, billing basis, headcount, server/instance count, percentage, timeline, end-customer type, and technical/compliance item [p. X].\n"
            "- Separate regulatory laws/frameworks from technical security controls (do not blend them into one phrase).\n"
            "- Attach every cost or duration strictly to the exact noun it modifies.\n"
            "- If Speaker A asks/guesses a premise and Speaker B corrects it ('No', 'actually'), record ONLY Speaker B's corrected fact.\n\n"
            "### Client Requirements & Open Questions\n"
            "- List every stated requirement, audit deadline, integration need, and unanswered request (including requested priority/category buckets the vendor never answered) [p. X].\n\n"
            "### Action Items & Next Steps\n"
            "- One bullet per distinct action item: <Exact Owner> — <Exact Task> — <Deadline/Condition> [p. X].\n"
            "- NEVER replace a third-party or absent person named in the transcript with one of the speaking participants.\n\n"
            if is_overview_query
            else "Answer the specific question directly without forcing summary headings. Keep anti-reversal, modifier binding, entity separation, and non-speaker owner rules strictly.\n\n"
        )
        system_instruction = (
            f"{system_instruction}\n\n"
            "MEETING TRANSCRIPT METADATA (authoritative — copy verbatim from the PDF):\n"
            f"- Filename: {transcript_info.get('filename', '')}\n"
            f"- Total Pages: {transcript_info.get('total_pages', '')}\n"
            f"- Title / Header: {transcript_info.get('header', '')}\n"
            f"- DETECTED_SPEAKERS (speaking turns only; other non-speaking people may be named in the text): {speakers_line}\n"
            f"{duration_meta}\n"
            "You are a strict, source-grounded document assistant.\n"
            "Use ONLY the provided document text and metadata header. Do not invent facts or omit key details.\n\n"
            f"{heading_rule}"
            "Additional strict rules:\n"
            "1. Never expand undefined acronyms or invent glossary/definition sections.\n"
            "2. When a name, company, bank, or term looks garbled by speech-to-text, quote the exact text and append '[possible STT error]'.\n"
            "3. Put [p. X] (matching the exact [Page X of N] marker) at the end of every factual bullet outside Meeting Details.\n"
            "4. Keep distinct facts concise and deduplicated—do not collapse multiple companies or skip late-meeting commercial details."
        )
    if doc_inventory_context:
        system_instruction = (
            f"{system_instruction}\n\n"
            f"SAVED DOCUMENT INVENTORY (authoritative — always use this exact list for counts, "
            f"filenames, and upload order):\n{doc_inventory_context}\n"
            "Rules:\n"
            "- When asked how many files/PDFs were uploaded, ALWAYS state the exact total count "
            "AND list every filename in order (oldest first -> newest last).\n"
            "- When asked 'and before that?', 'earlier?', or 'first one?', explicitly name the "
            "earlier file(s) uploaded before the most recent file.\n"
            "- Rely ONLY on this inventory for counts/filenames/order (ignore partial excerpts)."
        )
    if answer_style == "short" and not (use_rag_prompt and is_overview_query):
        system_instruction = (
            f"{system_instruction}\n\n"
            "REQUESTED FORMAT (SHORT): Keep your answer strictly concise—1 to 3 short sentences "
            "(or a few tiny bullets if listing). No intro fluff, no long paragraphs."
        )
    elif answer_style == "brief" and not (use_rag_prompt and is_overview_query):
        system_instruction = (
            f"{system_instruction}\n\n"
            "REQUESTED FORMAT (BRIEF): Write a crisp 1-sentence intro followed by 3–5 focused "
            "points covering the key takeaways clearly without rambling."
        )
    elif answer_style == "detailed" and not (use_rag_prompt and is_overview_query):
        system_instruction = (
            f"{system_instruction}\n\n"
            "REQUESTED FORMAT (DETAILED): Give a thorough, well-structured explanation using "
            "clear section headings or bullet points, including specific facts, examples, "
            "comparisons, and nuances."
        )
    if use_rag_prompt and is_overview_query and not transcript_info:
        depth_rule = {
            "short": (
                "Write a compact but INFORMATIVE summary (4–6 crisp bullet points or 1 sentence per section) "
                "covering the actual problem/topic, method/approach, key numbers/findings, and conclusion — "
                "NEVER stop after just 1 sentence repeating the title!"
            ),
            "brief": "2–3 focused sentences per section with the main terms and takeaways.",
            "detailed": "5–7 thorough sentences per section packed with specific facts, comparisons, dates, and examples.",
        }.get(answer_style, "3–4 informative sentences per section covering the main facts.")
        system_instruction = (
            f"{system_instruction}\n\n"
            "DOCUMENT SUMMARY FORMAT:\n"
            "1. Opening sentence: state the exact filename, total page count, and main sections.\n"
            f"2. Cover EVERY section/page shown in order: {depth_rule}\n"
            "3. Only include facts present in the excerpts."
        )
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

    # Isolate full-document summaries from prior chat history so titles, durations,
    # and formats from an earlier PDF in the same session never bleed into the new summary.
    effective_history = [] if (use_rag_prompt and is_overview_query) else _trim_history(history)
    for past_user_query, past_bot_response in effective_history:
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


def _split_oversized_pages(pages: list[dict[str, Any]], max_chars: int) -> list[dict[str, Any]]:
    """Split unusually large single pages on whitespace so map batches stay bounded."""
    if max_chars <= 0:
        return pages
    out: list[dict[str, Any]] = []
    for page in pages:
        text = (page.get("full_text") or page.get("excerpt") or "").strip()
        if len(text) <= max_chars:
            out.append(page)
            continue
        start = 0
        while start < len(text):
            end = min(len(text), start + max_chars)
            if end < len(text):
                split_at = text.rfind(" ", start, end)
                if split_at > start + (max_chars // 2):
                    end = split_at
            part = text[start:end].strip()
            if part:
                out.append({
                    "document_name": page["document_name"],
                    "page": page["page"],
                    "score": page.get("score", 1.0),
                    "excerpt": part[:240] + ("..." if len(part) > 240 else ""),
                    "full_text": part,
                })
            start = end
    return out


def _log_truncation_check(est_tokens: int, prompt_tokens: int | None, num_ctx: int, label: str) -> None:
    if prompt_tokens is None:
        return
    if prompt_tokens >= num_ctx - 256:
        logger.warning(
            "[%s] Prompt near num_ctx limit: prompt_eval_count=%s, num_ctx=%s",
            label,
            prompt_tokens,
            num_ctx,
        )
    elif prompt_tokens > 0 and est_tokens > prompt_tokens * 1.35:
        logger.warning(
            "[%s] Possible silent truncation: estimated=%s tokens vs evaluated=%s tokens",
            label,
            est_tokens,
            prompt_tokens,
        )


def _summarize_doc_batch(batch_text: str, doc_name: str, page_range: str) -> dict[str, Any]:
    """Extract factual notes from one page batch at temperature=0.0 (no invented expansions)."""
    model_name = settings.OLLAMA_MODEL
    url = f"{settings.ollama_base_url}/api/chat"
    batch_ctx = max(4096, min(settings.OLLAMA_SUMMARY_NUM_CTX, 8192))
    messages = [
        {
            "role": "system",
            "content": (
                "Extract ONLY explicit factual details, speaker attributions, numbers/currencies "
                "(bound to the exact noun they modify), client requirements, open questions, "
                "corrections ('No' / 'actually' overriding a guessed premise), disagreements, and "
                "closing action items from these pages into concise bullet points. "
                "Keep [p. X] page citations verbatim. "
                "NEVER expand acronyms unless explicitly defined in the text. "
                "Quote garbled speech-to-text words verbatim and tag '[possible STT error]'. "
                "Do NOT invent headings, glossaries, or external terms."
            ),
        },
        {
            "role": "user",
            "content": f"Document: {doc_name} ({page_range})\n\n{batch_text}",
        },
    ]
    payload = {
        "model": model_name,
        "messages": messages,
        "stream": False,
        "keep_alive": settings.OLLAMA_KEEP_ALIVE,
        "options": {"temperature": 0.0, "top_p": 0.9, "num_ctx": batch_ctx},
    }
    est_tokens = sum(len(m["content"]) for m in messages) // 4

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
            f"Ollama timed out after {settings.OLLAMA_TIMEOUT_SECONDS}s summarizing '{doc_name}'.",
            status_code=504,
            llm_ms=llm_ms,
        ) from exc
    except Exception as exc:
        llm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        raise LLMCallError(
            f"Ollama batch summary failed: {exc}",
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
            f"Ollama batch summary error ({resp.status_code}): {detail}",
            status_code=502,
            llm_ms=llm_ms,
        )

    data = resp.json()
    summary = mask_pii(((data.get("message") or {}).get("content") or "").strip())
    prompt_tokens, response_tokens = _extract_token_counts(data)
    _log_truncation_check(est_tokens, prompt_tokens, batch_ctx, f"map:{page_range}")
    return {
        "summary": summary,
        "llm_ms": llm_ms,
        "prompt_tokens": prompt_tokens,
        "response_tokens": response_tokens,
    }


def _reduce_pages_once(
    pages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], float, int, int]:
    """Run one map-reduce pass grouped per document."""
    expanded = _split_oversized_pages(pages, settings.SUMMARY_BATCH_CHARS)
    batches: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    current_len = 0
    current_doc: str | None = None

    for page in expanded:
        doc_name = page["document_name"]
        p_len = len(page.get("full_text") or page.get("excerpt") or "")
        if current and (doc_name != current_doc or current_len + p_len > settings.SUMMARY_BATCH_CHARS):
            batches.append(current)
            current = []
            current_len = 0
        current.append(page)
        current_doc = doc_name
        current_len += p_len
    if current:
        batches.append(current)

    reduced_sources: list[dict[str, Any]] = []
    total_ms = 0.0
    total_pt = 0
    total_rt = 0

    for batch in batches:
        doc_name = batch[0]["document_name"]
        page_nums = [int(p["page"]) for p in batch]
        p_start, p_end = min(page_nums), max(page_nums)
        page_range = f"Page {p_start}" if p_start == p_end else f"Pages {p_start}-{p_end}"
        batch_text = "\n\n".join(
            f"[Page {p['page']}]\n{p.get('full_text') or p.get('excerpt', '')}" for p in batch
        )
        try:
            res = _summarize_doc_batch(batch_text, doc_name, page_range)
        except LLMCallError as exc:
            raise LLMCallError(
                exc.message,
                status_code=exc.status_code,
                llm_ms=round(total_ms + exc.llm_ms, 2),
            ) from exc

        total_ms += res["llm_ms"]
        total_pt += res["prompt_tokens"] or 0
        total_rt += res["response_tokens"] or 0

        summary_text = res["summary"]
        if summary_text:
            reduced_sources.append({
                "document_name": doc_name,
                "page": p_start,
                "score": 1.0,
                "excerpt": summary_text[:240] + ("..." if len(summary_text) > 240 else ""),
                "full_text": f"[{page_range} Summary]\n{summary_text}",
            })

    return reduced_sources, total_ms, total_pt, total_rt


def build_map_reduce_sources(
    pages: list[dict[str, Any]],
    max_passes: int = 2,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Condense large documents into compact mini-summary sources fitting inside num_ctx."""
    working = pages
    total_ms = 0.0
    total_pt = 0
    total_rt = 0

    for _ in range(max_passes):
        try:
            reduced, pass_ms, pass_pt, pass_rt = _reduce_pages_once(working)
        except LLMCallError as exc:
            raise LLMCallError(
                exc.message,
                status_code=exc.status_code,
                llm_ms=round(total_ms + exc.llm_ms, 2),
            ) from exc
        total_ms += pass_ms
        total_pt += pass_pt
        total_rt += pass_rt
        if not reduced:
            break
        working = reduced
        total_chars = sum(len(s.get("full_text", "")) for s in working)
        if total_chars <= settings.OVERVIEW_MAX_SINGLE_PASS_CHARS or len(working) <= 1:
            break

    return working, {
        "llm_ms": round(total_ms, 2),
        "prompt_tokens": total_pt,
        "response_tokens": total_rt,
    }


def generate_answer(
    query: str,
    history: list[tuple[str, str]],
    sources: list[dict[str, Any]],
    use_rag_prompt: bool,
    current_datetime: str | None = None,
    user_profile_context: str | None = None,
    doc_inventory_context: str | None = None,
    transcript_info: dict[str, Any] | None = None,
    is_overview_query: bool = False,
    answer_style: str = "default",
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
        doc_inventory_context=doc_inventory_context,
        transcript_info=transcript_info,
        is_overview_query=is_overview_query,
        answer_style=answer_style,
    )

    rag_ctx = settings.OLLAMA_SUMMARY_NUM_CTX if is_overview_query else 6144
    eff_temp = 0.0 if (is_overview_query or use_rag_prompt) else (0.1 if (user_profile_context or doc_inventory_context) else 0.35)
    est_tokens = sum(len(m["content"]) for m in messages) // 4
    eff_ctx = max(settings.OLLAMA_NUM_CTX, rag_ctx) if use_rag_prompt else settings.OLLAMA_NUM_CTX
    payload = {
        "model": model_name,
        "messages": messages,
        "stream": False,
        "keep_alive": settings.OLLAMA_KEEP_ALIVE,
        "options": {
            "temperature": eff_temp,
            "top_p": 0.9,
            "num_ctx": eff_ctx,
            **({"num_predict": 2048} if is_overview_query else {}),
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
    logger.info("[generate_answer] model=%s prompt_eval_count=%s eval_count=%s num_ctx=%s llm_ms=%.2f", model_name, prompt_tokens, response_tokens, eff_ctx, llm_ms)
    _log_truncation_check(est_tokens, prompt_tokens, eff_ctx, "generate_answer")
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
    doc_inventory_context: str | None = None,
    transcript_info: dict[str, Any] | None = None,
    is_overview_query: bool = False,
    answer_style: str = "default",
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
        doc_inventory_context=doc_inventory_context,
        transcript_info=transcript_info,
        is_overview_query=is_overview_query,
        answer_style=answer_style,
    )

    rag_ctx = settings.OLLAMA_SUMMARY_NUM_CTX if is_overview_query else 6144
    eff_temp = 0.0 if (is_overview_query or use_rag_prompt) else (0.1 if (user_profile_context or doc_inventory_context) else 0.35)
    est_tokens = sum(len(m["content"]) for m in messages) // 4
    eff_ctx = max(settings.OLLAMA_NUM_CTX, rag_ctx) if use_rag_prompt else settings.OLLAMA_NUM_CTX
    payload = {
        "model": model_name,
        "messages": messages,
        "stream": True,
        "keep_alive": settings.OLLAMA_KEEP_ALIVE,
        "options": {
            "temperature": eff_temp,
            "top_p": 0.9,
            "num_ctx": eff_ctx,
            **({"num_predict": 2048} if is_overview_query else {}),
        },
    }

    t0 = time.perf_counter()
    parts: list[str] = []
    final_data: dict[str, Any] = {}
    prefix_header = ""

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
    logger.info("[generate_answer_stream] model=%s prompt_eval_count=%s eval_count=%s num_ctx=%s llm_ms=%.2f", model_name, prompt_tokens, response_tokens, eff_ctx, llm_ms)
    _log_truncation_check(est_tokens, prompt_tokens, eff_ctx, "generate_answer_stream")
    yield {
        "type": "done",
        "answer": answer,
        "llm_ms": llm_ms,
        "prompt_tokens": prompt_tokens,
        "response_tokens": response_tokens,
        "model_name": final_data.get("model") or model_name,
    }


def verify_summary(source_text: str, draft: str) -> dict[str, Any]:
    """Second-pass non-destructive editor at temperature=0.0 (env-gated via ENABLE_VERIFY_PASS)."""
    model_name = settings.OLLAMA_MODEL
    url = f"{settings.ollama_base_url}/api/chat"
    verify_ctx = max(4096, settings.OLLAMA_SUMMARY_NUM_CTX)
    system_prompt = (
        "You are a strict, source-grounded document assistant. "
        "Use ONLY the provided document text and metadata header. Do not invent facts or omit key details. "
        "Keep all five top-level ### headings in order: "
        "### Meeting Details, ### Participants & Companies, ### Key Facts & Numbers, "
        "### Client Requirements & Open Questions, ### Action Items & Next Steps. "
        "Never nest one section inside another, never skip any section, never expand undefined acronyms, "
        "and never swap an absent/non-speaking person with a speaking participant."
    )
    prompt = (
        "Edit the DRAFT against the SOURCE below.\n"
        "- KEEP all five top-level ### headings and every supported fact, number, cost, "
        "billing basis, company, cloud account, non-speaker name, deadline, and [p. X] citation.\n"
        "- Check if the SOURCE mentions details the DRAFT omitted (such as costs, billing basis, "
        "third-party vendors, end-customer type, office locations, unanswered requests, or exact "
        "action-item owners/deadlines) and add them back with [p. X].\n"
        "- Fix any reversed Q&A answer, swapped owner, misbound price, or invented acronym "
        "expansion instead of deleting the bullet.\n"
        "- Do NOT swap an absent person named in the SOURCE with a speaking participant.\n"
        "- Only delete a claim if it is completely absent from the SOURCE.\n"
        "Output ONLY the corrected markdown response.\n\n"
        f"SOURCE:\n{source_text}\n\nDRAFT:\n{draft}"
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]
    payload = {
        "model": model_name,
        "messages": messages,
        "stream": False,
        "keep_alive": settings.OLLAMA_KEEP_ALIVE,
        "options": {
            "temperature": 0.0,
            "top_p": 0.9,
            "num_ctx": verify_ctx,
            "num_predict": 2048,
        },
    }
    est_tokens = sum(len(m["content"]) for m in messages) // 4
    t0 = time.perf_counter()
    resp = requests.post(url, json=payload, timeout=settings.OLLAMA_TIMEOUT_SECONDS)
    llm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    resp.raise_for_status()
    data = resp.json()
    content = mask_pii(((data.get("message") or {}).get("content") or "").strip()) or draft
    pt, rt = _extract_token_counts(data)
    logger.info("[verify_summary] model=%s prompt_eval_count=%s eval_count=%s llm_ms=%.2f", model_name, pt, rt, llm_ms)
    _log_truncation_check(est_tokens, pt, verify_ctx, "verify_summary")
    return {"content": content, "llm_ms": llm_ms, "prompt_tokens": pt, "response_tokens": rt}


def generate_sectioned_summary_stream(
    filename: str,
    total_pages: int,
    sections: list[dict[str, Any]],
    is_detail: bool = False,
    answer_style: str = "brief",
) -> Generator[dict[str, Any], None, None]:
    """Map-reduce streaming summary: summarizes each detected document section separately.

    Streams Unit/Section 1 immediately instead of blocking behind a long spinner, and keeps
    every prompt compact so small local CPU models (llama3.2 3.2B) cover every section accurately.
    """
    model_name = settings.OLLAMA_MODEL
    url = f"{settings.ollama_base_url}/api/chat"
    t0 = time.perf_counter()

    full_parts: list[str] = []
    total_prompt_tokens = 0
    total_response_tokens = 0
    saw_tokens = False

    intro = (
        f"{filename} is a {total_pages}-page document organized into "
        f"{len(sections)} sections:\n\n"
    )
    full_parts.append(intro)
    yield {"type": "token", "text": intro}

    effective_style = "detailed" if is_detail else answer_style
    if effective_style == "short":
        sentence_guide = "EXACTLY 1 crisp, concise sentence capturing the core topic"
        num_predict = 80
    elif effective_style == "detailed":
        sentence_guide = "5 to 7 thorough, specific sentences with every key definition, comparison, date, tool, and example"
        num_predict = 320
    else:
        sentence_guide = "2 to 3 dense, specific sentences"
        num_predict = 150

    sys_prompt = (
        "You are a precise document summarizer. Summarize ONLY the provided section excerpt "
        f"in {sentence_guide}. Pack in concrete terms, definitions, comparisons, dates, "
        "tools, methods, and examples actually present in the text. "
        "Do NOT repeat the section title, do NOT write an intro or closing sentence, "
        "and do NOT invent anything not in the excerpt."
    )
    lead_re = re.compile(
        r"^\s*(here\s+(is|are)\s+(a|the)\s+[^:\n]{0,70}:)\s*",
        re.IGNORECASE,
    )

    for sec in sections:
        header = f"**{sec['title']} ({sec['page_span']}):** "
        full_parts.append(header)
        yield {"type": "token", "text": header}

        payload = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {
                    "role": "user",
                    "content": f"Section: {sec['title']} ({sec['page_span']})\n\n{sec['text']}",
                },
            ],
            "stream": True,
            "keep_alive": settings.OLLAMA_KEEP_ALIVE,
            "options": {
                "temperature": 0.1,
                "num_ctx": 2048 if effective_style != "detailed" else 3072,
                "num_predict": num_predict,
            },
        }

        try:
            with requests.post(
                url, json=payload, stream=True, timeout=settings.OLLAMA_TIMEOUT_SECONDS
            ) as resp:
                if resp.status_code != 200:
                    llm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    raise LLMCallError(
                        f"Ollama error ({resp.status_code}) while summarizing {sec['title']}.",
                        status_code=502,
                        llm_ms=llm_ms,
                    )
                pending = ""
                final_chunk: dict[str, Any] = {}
                checked_lead = False
                sec_raw_lead = ""
                for raw_line in resp.iter_lines(decode_unicode=True):
                    if not raw_line:
                        continue
                    try:
                        chunk = json.loads(raw_line)
                    except json.JSONDecodeError:
                        continue
                    token = (chunk.get("message") or {}).get("content") or ""
                    if token:
                        if not checked_lead:
                            sec_raw_lead += token
                            if "\n" in sec_raw_lead or ":" in sec_raw_lead or len(sec_raw_lead) >= 90:
                                cleaned = lead_re.sub("", sec_raw_lead)
                                checked_lead = True
                                pending += cleaned
                                full_parts.append(cleaned)
                        else:
                            full_parts.append(token)
                            pending += token
                        if checked_lead and any(ch in token for ch in (" ", "\n", "\t")):
                            last_ws = max(
                                pending.rfind(" "), pending.rfind("\n"), pending.rfind("\t")
                            )
                            flush_part = pending[: last_ws + 1]
                            pending = pending[last_ws + 1 :]
                            if flush_part:
                                yield {"type": "token", "text": mask_pii(flush_part)}
                    if chunk.get("done"):
                        final_chunk = chunk
                        break
                if not checked_lead and sec_raw_lead:
                    cleaned = lead_re.sub("", sec_raw_lead)
                    pending += cleaned
                    full_parts.append(cleaned)
                if pending:
                    yield {"type": "token", "text": mask_pii(pending)}
                pt, rt = _extract_token_counts(final_chunk)
                if pt is not None:
                    total_prompt_tokens += pt
                    saw_tokens = True
                if rt is not None:
                    total_response_tokens += rt
                    saw_tokens = True
        except LLMCallError:
            raise
        except Exception as exc:
            llm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            raise LLMCallError(
                f"Unable to stream section summary from Ollama: {exc}",
                status_code=502,
                llm_ms=llm_ms,
            ) from exc

        sep = "\n\n"
        full_parts.append(sep)
        yield {"type": "token", "text": sep}

    llm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    answer = mask_pii("".join(full_parts).strip())
    yield {
        "type": "done",
        "answer": answer,
        "llm_ms": llm_ms,
        "prompt_tokens": total_prompt_tokens if saw_tokens else None,
        "response_tokens": total_response_tokens if saw_tokens else None,
        "model_name": model_name,
    }


# ---------- Phase 3: Two-Stage Schema-Constrained Extraction + Deterministic Renderer ----------

class EntityItem(BaseModel):
    name: str
    role: str = ""
    company_or_parent: str = ""
    location: str = ""
    cloud_or_platform: str = ""
    is_speaking_participant: bool = False
    turn_count_if_transcript: int | None = None
    page: int = 1


class FactMetricItem(BaseModel):
    statement: str
    exact_value: str = ""
    applies_to: str = ""
    status: Literal[
        "active",
        "superseded",
        "rejected_hypothesis",
        "historical",
        "unconfirmed_stt",
    ] = "active"
    page: int = 1


class RequirementItem(BaseModel):
    item: str
    requested_by: str = ""
    status: str = "open"
    page: int = 1


class CoreExtraction(BaseModel):
    title: str = ""
    date_or_range: str = ""
    document_notes: str = ""
    entities: list[EntityItem] = Field(default_factory=list)
    facts_and_metrics: list[FactMetricItem] = Field(default_factory=list)
    requirements_and_open_questions: list[RequirementItem] = Field(default_factory=list)


class ActionItemRecord(BaseModel):
    id: str | None = None
    task: str
    owner: str
    owner_org_or_role: str = ""
    due_date_or_condition: str = ""
    status: str = ""
    blocker_or_dependency: str = ""
    verbatim_quote: str = ""
    page: int = 1


class ActionItemsExtraction(BaseModel):
    action_items: list[ActionItemRecord] = Field(default_factory=list)


def _call_ollama_json(
    system_prompt: str,
    user_prompt: str,
    schema_cls: type[BaseModel],
    label: str,
    num_ctx: int | None = None,
    num_predict: int = 2560,
) -> tuple[BaseModel | None, dict[str, Any]]:
    """Invoke native Ollama /api/chat with Pydantic JSON schema format."""
    model_name = settings.OLLAMA_MODEL
    url = f"{settings.ollama_base_url}/api/chat"
    eff_ctx = num_ctx or max(4096, settings.OLLAMA_SUMMARY_NUM_CTX)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    payload = {
        "model": model_name,
        "messages": messages,
        "stream": False,
        "keep_alive": settings.OLLAMA_KEEP_ALIVE,
        "format": schema_cls.model_json_schema(),
        "options": {
            "temperature": 0.0,
            "top_p": 0.9,
            "num_ctx": eff_ctx,
            "num_predict": num_predict,
        },
    }
    est_tokens = sum(len(m["content"]) for m in messages) // 4
    t0 = time.perf_counter()
    resp = requests.post(url, json=payload, timeout=settings.OLLAMA_TIMEOUT_SECONDS)
    llm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if resp.status_code != 200:
        raise LLMCallError(
            f"Ollama error ({resp.status_code}) in {label}: {resp.text[:250]}",
            status_code=502,
            llm_ms=llm_ms,
        )
    data = resp.json()
    pt, rt = _extract_token_counts(data)
    _log_truncation_check(est_tokens, pt, eff_ctx, label)
    raw_content = ((data.get("message") or {}).get("content") or "").strip()
    stats = {"llm_ms": llm_ms, "prompt_tokens": pt, "response_tokens": rt, "model_name": data.get("model") or model_name}

    parsed_obj: BaseModel | None = None
    try:
        parsed_obj = schema_cls.model_validate_json(raw_content)
    except Exception:
        # Fallback: extract outermost JSON object if the model wrapped it in text/fences
        start_i = raw_content.find("{")
        end_i = raw_content.rfind("}")
        if start_i >= 0 and end_i > start_i:
            try:
                parsed_obj = schema_cls.model_validate_json(raw_content[start_i : end_i + 1])
            except Exception as exc:
                logger.warning("[%s] JSON validation failed: %s", label, exc)
    return parsed_obj, stats


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def _verify_and_dedup_action_items(
    items: list[ActionItemRecord],
    pages: list[dict[str, Any]],
) -> list[ActionItemRecord]:
    """Verify IDs and owner tokens against parsed.json page text; flag unmatched owners [verify owner]."""
    page_map = {int(p["page"]): _norm_ws(str(p.get("text", ""))) for p in pages}
    all_text = " ".join(page_map.values())
    total_pages = max(page_map.keys(), default=1)
    seen_tasks: set[str] = set()
    cleaned: list[ActionItemRecord] = []

    for item in items:
        task_text = (item.task or "").strip()
        if not task_text:
            continue
        task_key = _norm_ws(task_text)[:90]
        if task_key in seen_tasks:
            continue
        seen_tasks.add(task_key)

        pno = max(1, min(int(item.page or 1), total_pages))
        p_text = page_map.get(pno, all_text)

        # Clean bogus IDs (never keep task sentences inside ID column)
        item_id = (item.id or "").strip() or None
        if item_id:
            if len(item_id) > 20 or " " in item_id.strip():
                item_id = None
            else:
                norm_id = _norm_ws(item_id)
                if norm_id not in p_text and norm_id not in all_text:
                    item_id = None

        owner_raw = (item.owner or "").strip() or "Not specified"
        owner_tokens = [tok for tok in re.findall(r"[a-z]{3,}", owner_raw.lower()) if tok not in {"team", "lead", "from", "the", "and", "ops"}]
        if owner_raw.lower() != "not specified" and owner_tokens:
            if not any(tok in p_text or tok in all_text for tok in owner_tokens):
                if "[verify owner]" not in owner_raw.lower():
                    owner_raw = f"{owner_raw} [verify owner]"

        cleaned.append(
            item.model_copy(
                update={
                    "id": item_id,
                    "task": task_text,
                    "owner": owner_raw,
                    "page": pno,
                }
            )
        )
    return cleaned


def _fmt_cite(page: int | None, total_pages: int) -> str:
    p = max(1, min(int(page or 1), max(1, total_pages)))
    return f"[p. {p}]"


def _fmt_status_tag(status: str) -> str:
    st = (status or "").strip().lower()
    if st in ("", "active", "open"):
        return ""
    if st == "unconfirmed_stt":
        return " [possible STT error]"
    if st == "rejected_hypothesis":
        return " [rejected hypothesis]"
    return f" [{st.replace('_', ' ')}]"


def _escape_md_cell(val: str) -> str:
    return re.sub(r"\s+", " ", (val or "").replace("|", "/")).strip() or "-"


def render_structured_summary(
    parsed_doc: dict[str, Any],
    core: CoreExtraction,
    actions: list[ActionItemRecord],
) -> str:
    """Deterministically render Stage 1 + Stage 2 JSON into clean non-nested ### Markdown."""
    doc_type = str(parsed_doc.get("doc_type") or "document")
    filename = str(parsed_doc.get("filename") or "Unknown")
    total_pages = int(parsed_doc.get("total_pages") or 1)
    header = str(parsed_doc.get("header") or "").strip()
    title = (core.title or header or filename).strip()
    date_val = (core.date_or_range or "").strip()

    lines: list[str] = []

    if doc_type == "meeting_transcript":
        lines.append("### Meeting Details")
        lines.append(f"- File: {filename} ({total_pages} page{'s' if total_pages != 1 else ''})")
        lines.append(f"- Title / Header: {header or title}")
        if date_val:
            lines.append(f"- Date / Time: {date_val}")
        if parsed_doc.get("speakers_summary"):
            lines.append(f"- Speaking Participants: {', '.join(parsed_doc['speakers_summary'])}")
        if parsed_doc.get("header_duration"):
            lines.append(f"- Header Duration: {parsed_doc['header_duration']}")
        if parsed_doc.get("last_timestamp"):
            lines.append(f"- Last Transcript Timestamp: {parsed_doc['last_timestamp']}")
        if parsed_doc.get("cutoff_warning"):
            lines.append(f"- Cutoff Note: {parsed_doc['cutoff_warning']}")
        lines.append("")

        lines.append("### Participants & Companies")
        if core.entities:
            for e in core.entities:
                bits = [e.name]
                if e.is_speaking_participant and e.turn_count_if_transcript:
                    bits.append(f"({e.turn_count_if_transcript} turns)")
                elif not e.is_speaking_participant and e.role:
                    bits.append(f"— {e.role}")
                extra = []
                if e.role and e.is_speaking_participant:
                    extra.append(e.role)
                if e.company_or_parent:
                    extra.append(f"org: {e.company_or_parent}")
                if e.location:
                    extra.append(f"location: {e.location}")
                if e.cloud_or_platform:
                    extra.append(f"platform/cloud: {e.cloud_or_platform}")
                tail = f" ({'; '.join(extra)})" if extra else ""
                lines.append(f"- {' '.join(bits)}{tail} {_fmt_cite(e.page, total_pages)}")
        else:
            lines.append("Not specified in text.")
        lines.append("")

        lines.append("### Key Facts & Numbers")
        if core.facts_and_metrics:
            for f in core.facts_and_metrics:
                val = f" [{f.exact_value}]" if f.exact_value and f.exact_value not in f.statement else ""
                app = f" (applies to: {f.applies_to})" if f.applies_to else ""
                lines.append(f"- {f.statement}{val}{app}{_fmt_status_tag(f.status)} {_fmt_cite(f.page, total_pages)}")
        else:
            lines.append("Not specified in text.")
        lines.append("")

        lines.append("### Client Requirements & Open Questions")
        if core.requirements_and_open_questions:
            for r in core.requirements_and_open_questions:
                who = f" (requested by: {r.requested_by})" if r.requested_by else ""
                lines.append(f"- {r.item}{who}{_fmt_status_tag(r.status)} {_fmt_cite(r.page, total_pages)}")
        else:
            lines.append("Not specified in text.")
        lines.append("")

        lines.append("### Action Items & Next Steps")
        if actions:
            for a in actions:
                owner_lbl = a.owner + (f" ({a.owner_org_or_role})" if a.owner_org_or_role else "")
                due = f" — Due/Condition: {a.due_date_or_condition}" if a.due_date_or_condition else ""
                blk = f" — Blocked/Held: {a.blocker_or_dependency}" if a.blocker_or_dependency else ""
                st = f" [{a.status}]" if a.status else ""
                id_prefix = f"{a.id}: " if a.id else ""
                lines.append(f"- {id_prefix}{owner_lbl} — {a.task}{due}{blk}{st} {_fmt_cite(a.page, total_pages)}")
        else:
            lines.append("Not specified in text.")
        return mask_pii("\n".join(lines).strip())

    if doc_type == "email_thread":
        lines.append("### Thread Overview")
        lines.append(f"- File: {filename} ({total_pages} page{'s' if total_pages != 1 else ''})")
        lines.append(f"- Subject / Title: {title}")
        if date_val:
            lines.append(f"- Date Range: {date_val}")
        if core.document_notes:
            lines.append(f"- Notes: {core.document_notes}")
        lines.append("")

        lines.append("### Participants & Organizations")
        if core.entities:
            for e in core.entities:
                meta = [x for x in (e.role, e.company_or_parent, e.location, e.cloud_or_platform) if x]
                tail = f" ({'; '.join(meta)})" if meta else ""
                lines.append(f"- {e.name}{tail} {_fmt_cite(e.page, total_pages)}")
        else:
            lines.append("Not specified in text.")
        lines.append("")

        current_facts = [f for f in core.facts_and_metrics if f.status in ("active", "superseded", "rejected_hypothesis")]
        tech_facts = [f for f in core.facts_and_metrics if f not in current_facts]

        lines.append("### Current Position vs. Superseded Proposals")
        if current_facts:
            for f in current_facts:
                val = f" [{f.exact_value}]" if f.exact_value and f.exact_value not in f.statement else ""
                app = f" (applies to: {f.applies_to})" if f.applies_to else ""
                lines.append(f"- {f.statement}{val}{app}{_fmt_status_tag(f.status)} {_fmt_cite(f.page, total_pages)}")
        else:
            lines.append("Not specified in text.")
        lines.append("")

        lines.append("### Key Technical & Compliance Details")
        if tech_facts or core.requirements_and_open_questions:
            for f in tech_facts:
                val = f" [{f.exact_value}]" if f.exact_value and f.exact_value not in f.statement else ""
                lines.append(f"- {f.statement}{val}{_fmt_status_tag(f.status)} {_fmt_cite(f.page, total_pages)}")
            for r in core.requirements_and_open_questions:
                who = f" (requested by: {r.requested_by})" if r.requested_by else ""
                lines.append(f"- {r.item}{who}{_fmt_status_tag(r.status)} {_fmt_cite(r.page, total_pages)}")
        else:
            lines.append("Not specified in text.")
        lines.append("")

        lines.append("### Open Dependencies & Action Items")
        if actions:
            for a in actions:
                owner_lbl = a.owner + (f" ({a.owner_org_or_role})" if a.owner_org_or_role else "")
                due = f" — Due/Condition: {a.due_date_or_condition}" if a.due_date_or_condition else ""
                blk = f" — Blocked/Held: {a.blocker_or_dependency}" if a.blocker_or_dependency else ""
                st = f" [{a.status}]" if a.status else ""
                lines.append(f"- {owner_lbl} — {a.task}{due}{blk}{st} {_fmt_cite(a.page, total_pages)}")
        else:
            lines.append("Not specified in text.")
        return mask_pii("\n".join(lines).strip())

    # Standard / structured document (incident memos, reports, tables)
    lines.append("### Document Overview")
    lines.append(f"- File: {filename} ({total_pages} page{'s' if total_pages != 1 else ''})")
    lines.append(f"- Title: {title}")
    if date_val:
        lines.append(f"- Date: {date_val}")
    if core.document_notes:
        lines.append(f"- Summary Notes: {core.document_notes}")
    if core.entities:
        ent_list = "; ".join(
            f"{e.name}" + (f" ({e.role})" if e.role else "")
            for e in core.entities
        )
        lines.append(f"- Key Parties / Owners Named: {ent_list}")
    lines.append("")

    findings = [
        f for f in core.facts_and_metrics
        if f.status == "rejected_hypothesis"
        or any(k in (f.statement + " " + f.applies_to).lower() for k in ("root cause", "cause", "hypothesis", "regression", "blame", "uptime", "config"))
    ]
    metrics = [f for f in core.facts_and_metrics if f not in findings]

    lines.append("### Key Facts & Metrics")
    if metrics or core.requirements_and_open_questions:
        for f in metrics:
            val = f" [{f.exact_value}]" if f.exact_value and f.exact_value not in f.statement else ""
            app = f" (applies to: {f.applies_to})" if f.applies_to else ""
            lines.append(f"- {f.statement}{val}{app}{_fmt_status_tag(f.status)} {_fmt_cite(f.page, total_pages)}")
        for r in core.requirements_and_open_questions:
            who = f" (by: {r.requested_by})" if r.requested_by else ""
            lines.append(f"- {r.item}{who}{_fmt_status_tag(r.status)} {_fmt_cite(r.page, total_pages)}")
    else:
        lines.append("Not specified in text.")
    lines.append("")

    lines.append("### Root Cause / Core Findings")
    if findings:
        for f in findings:
            val = f" [{f.exact_value}]" if f.exact_value and f.exact_value not in f.statement else ""
            app = f" (applies to: {f.applies_to})" if f.applies_to else ""
            lines.append(f"- {f.statement}{val}{app}{_fmt_status_tag(f.status)} {_fmt_cite(f.page, total_pages)}")
    else:
        lines.append("Not specified in text.")
    lines.append("")

    lines.append("### Action Items & Ownership")
    if actions:
        has_ids_or_cols = any(a.id or a.status or a.due_date_or_condition for a in actions)
        if has_ids_or_cols:
            lines.append("| ID | Task | Owner | Due Date | Status | Page |")
            lines.append("| --- | --- | --- | --- | --- | --- |")
            for a in actions:
                owner_cell = a.owner + (f" ({a.owner_org_or_role})" if a.owner_org_or_role else "")
                task_cell = a.task + (f" (Blocked: {a.blocker_or_dependency})" if a.blocker_or_dependency else "")
                lines.append(
                    f"| {_escape_md_cell(a.id or '-')} "
                    f"| {_escape_md_cell(task_cell)} "
                    f"| {_escape_md_cell(owner_cell)} "
                    f"| {_escape_md_cell(a.due_date_or_condition or '-')} "
                    f"| {_escape_md_cell(a.status or '-')} "
                    f"| p. {a.page} |"
                )
        else:
            for a in actions:
                owner_lbl = a.owner + (f" ({a.owner_org_or_role})" if a.owner_org_or_role else "")
                lines.append(f"- {owner_lbl} — {a.task} {_fmt_cite(a.page, total_pages)}")
    else:
        lines.append("Not specified in text.")

    return mask_pii("\n".join(lines).strip())


def summarize_document_two_stage(
    parsed_doc: dict[str, Any],
    question: str = "Summarize this document.",
) -> dict[str, Any]:
    """Stateless two-stage Pydantic JSON extraction + deterministic Markdown renderer.

    Never uses prior chat history or top_k vector chunks. Preserves Markdown tables,
    exact filenames, page citations, rejected hypotheses, superseded terms, and exact owners.
    """
    full_text = str(parsed_doc.get("full_text") or "")
    pages = list(parsed_doc.get("pages") or [])
    doc_type = str(parsed_doc.get("doc_type") or "document")

    stage1_sys = (
        "Return valid JSON matching the CoreExtraction schema strictly from the SOURCE document. "
        "Do NOT invent facts, do NOT expand undefined acronyms, and do NOT carry over any outside info.\n"
        "Rules:\n"
        "- Extract title, date_or_range, and concise document_notes verbatim from header/text.\n"
        "- entities: list EVERY organization separately (client, parent, vendor, third-party SaaS) "
        "with role, location, cloud_or_platform, AND every explicitly named person (both speaking "
        "and non-speaking). Set is_speaking_participant=true and turn_count_if_transcript only from "
        "DETECTED_SPEAKERS on transcripts. Never list tools/laws/services as entities.\n"
        "- facts_and_metrics: extract EVERY concrete figure, currency/cost, percentage, count, "
        "zero-impact/negative statement (e.g., zero lost, zero breach), before->after config change, "
        "billing basis, end-customer type, and technical/compliance item with exact page number.\n"
        "  * Anti-reversal: when a guess is corrected ('No', 'actually'), record ONLY the corrected answer as 'active'.\n"
        "  * Rejected hypotheses: keep disproven/initial blame as status='rejected_hypothesis'.\n"
        "  * Superseded vs active: mark earlier offers/deadlines 'superseded' and final/latest ones 'active'.\n"
        "  * Metric binding: keep one-time vs recurring, discounted vs waived, cloud bill vs revenue, free scan vs infra spend distinct.\n"
        "  * Laws vs controls: keep regulatory laws/frameworks separate from technical security controls.\n"
        "  * STT noise: mark garbled speech-to-text terms as status='unconfirmed_stt' quoting exact text.\n"
        "- requirements_and_open_questions: include deadlines, integrations, and any priority/category "
        "requests never answered (status='unanswered')."
    )
    stage2_sys = (
        "Return valid JSON matching the ActionItemsExtraction schema strictly from the SOURCE document. "
        "Extract EVERY tracked action-item table row, commitment, and follow-up.\n"
        "Rules:\n"
        "- Copy id verbatim ONLY when an explicit ID column/label exists (e.g., AB-01); otherwise null. "
        "NEVER copy task text into id.\n"
        "- Extract ONE item per distinct table row (never split one wrapped row into multiple items).\n"
        "- Copy owner verbatim from the table row or text; NEVER swap an absent/non-speaking person "
        "with a speaking participant, and NEVER flip a vendor task onto the client.\n"
        "- Capture due_date_or_condition separately from quote expiration dates, capture exact status, "
        "and record blocker_or_dependency (e.g., held pending someone who is out of office).\n"
        "- Set page to the exact [Page X of N] number containing that item and include a short verbatim_quote."
    )

    total_pt = 0
    total_rt = 0
    total_ms = 0.0
    model_name = settings.OLLAMA_MODEL

    # Stage 1: CoreExtraction (with sequential 3-page map fallback if very long)
    est_doc_tokens = len(full_text) // 4
    eff_ctx = max(4096, settings.OLLAMA_SUMMARY_NUM_CTX)
    if est_doc_tokens <= int(eff_ctx * 0.72):
        core_obj, s1 = _call_ollama_json(
            stage1_sys,
            f"DOCUMENT_TYPE: {doc_type}\nREQUEST: {question}\n\nSOURCE:\n{full_text}",
            CoreExtraction,
            "stage1_core_extraction",
            num_ctx=eff_ctx,
            num_predict=2560,
        )
        total_ms += s1["llm_ms"]
        total_pt += s1["prompt_tokens"] or 0
        total_rt += s1["response_tokens"] or 0
        model_name = s1["model_name"]
    else:
        # Map 3-page batches into merged CoreExtraction
        merged = CoreExtraction()
        for i in range(0, len(pages), 3):
            batch_pages = pages[i : i + 3]
            batch_text = "\n\n".join(
                f"--- [Page {p['page']} of {parsed_doc.get('total_pages', len(pages))}] ---\n{p['text']}"
                for p in batch_pages
            )
            part_obj, s1p = _call_ollama_json(
                stage1_sys,
                f"DOCUMENT_TYPE: {doc_type}\nPARTIAL BATCH {i // 3 + 1}\n\nSOURCE:\n{batch_text}",
                CoreExtraction,
                f"stage1_batch_{i // 3 + 1}",
                num_ctx=eff_ctx,
                num_predict=2048,
            )
            total_ms += s1p["llm_ms"]
            total_pt += s1p["prompt_tokens"] or 0
            total_rt += s1p["response_tokens"] or 0
            model_name = s1p["model_name"]
            if isinstance(part_obj, CoreExtraction):
                if not merged.title and part_obj.title:
                    merged.title = part_obj.title
                if not merged.date_or_range and part_obj.date_or_range:
                    merged.date_or_range = part_obj.date_or_range
                merged.entities.extend(part_obj.entities)
                merged.facts_and_metrics.extend(part_obj.facts_and_metrics)
                merged.requirements_and_open_questions.extend(part_obj.requirements_and_open_questions)
        core_obj = merged

    # Stage 2: ActionItemsExtraction (separate stateless call)
    act_obj, s2 = _call_ollama_json(
        stage2_sys,
        f"DOCUMENT_TYPE: {doc_type}\n\nSOURCE:\n{full_text}",
        ActionItemsExtraction,
        "stage2_action_items",
        num_ctx=eff_ctx,
        num_predict=2048,
    )
    total_ms += s2["llm_ms"]
    total_pt += s2["prompt_tokens"] or 0
    total_rt += s2["response_tokens"] or 0

    if not isinstance(core_obj, CoreExtraction):
        core_obj = CoreExtraction(
            title=str(parsed_doc.get("header") or parsed_doc.get("filename") or ""),
            document_notes="Structured extraction fallback triggered.",
        )
    raw_actions = act_obj.action_items if isinstance(act_obj, ActionItemsExtraction) else []
    verified_actions = _verify_and_dedup_action_items(raw_actions, pages)

    rendered = render_structured_summary(parsed_doc, core_obj, verified_actions)
    return {
        "answer": rendered,
        "llm_ms": round(total_ms, 2),
        "prompt_tokens": total_pt,
        "response_tokens": total_rt,
        "model_name": model_name,
        "stage1_stats": s1 if est_doc_tokens <= int(eff_ctx * 0.72) else {"batched": True},
        "stage2_stats": s2,
        "action_item_count": len(verified_actions),
    }
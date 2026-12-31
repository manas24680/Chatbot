"""Layer 3: PDF/TXT parsing, overlapping chunking, Ollama embeddings, and NumPy vector search."""

from __future__ import annotations

import io
import json
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np
import requests
from pypdf import PdfReader

try:
    import pymupdf
except ImportError:
    pymupdf = None

from app.config import STORAGE_DIR, settings

_PAGE_PREFIX_RE = re.compile(r"^\[Page \d+\]\s*")
_STOP_BADGE_WORDS = {
    "A", "I", "OK", "NO", "HI", "IN", "ON", "AT", "TO", "OF", "OR", "AS",
    "BY", "UP", "IF", "IS", "IT", "AM", "PM", "ID", "AI", "US", "WE", "HE",
    "ME", "MY", "SO", "DO", "GO", "AN",
}


class DocumentExtractionError(ValueError):
    """Raised when an uploaded file cannot be parsed or yields no text."""


class EmbeddingError(RuntimeError):
    """Raised when calling the local Ollama embedding endpoint fails."""

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


_user_locks_guard = threading.Lock()
_user_locks: dict[int, threading.Lock] = {}


def _get_user_lock(user_id: int) -> threading.Lock:
    with _user_locks_guard:
        if user_id not in _user_locks:
            _user_locks[user_id] = threading.Lock()
        return _user_locks[user_id]


def get_user_storage_dir(user_id: int) -> Path:
    """Return (and ensure creation of) backend/storage/user_{user_id}/."""
    user_dir = STORAGE_DIR / f"user_{user_id}"
    user_dir.mkdir(parents=True, exist_ok=True)
    return user_dir


def _chunks_path(user_id: int) -> Path:
    return get_user_storage_dir(user_id) / "chunks.json"


def _vectors_path(user_id: int) -> Path:
    return get_user_storage_dir(user_id) / "vectors.npy"


def _clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


_SPEAKER_LINE_RE = re.compile(
    r"^[ \t]*(?:([A-Za-z]{1,2})[ \t]+)?([A-Z][A-Za-z'.]*(?:[ \t]+[A-Z][A-Za-z'.]*){1,3})[ \t]+(\d{1,2}:\d{2}(?::\d{2})?)[ \t]*$"
)
_TS_ONLY_RE = re.compile(r"\b(\d{1,2}:\d{2}(?::\d{2})?)\b")
_DURATION_HEADER_RE = re.compile(
    r"\b(?:(\d{1,2})h[ \t]*)?(?:(\d{1,3})m[ \t]*)?(?:(\d{1,2})s)\b|\b(\d{1,2})h[ \t]*(\d{1,2})m\b",
    re.IGNORECASE,
)


def _parse_ts_seconds(ts: str) -> int:
    parts = [int(x) for x in ts.split(":")]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    return 0


def _parse_duration_header(header_text: str) -> tuple[str | None, int | None]:
    for m in _DURATION_HEADER_RE.finditer(header_text):
        raw = m.group(0).strip()
        if m.group(4) and m.group(5):
            secs = int(m.group(4)) * 3600 + int(m.group(5)) * 60
            return raw, secs
        h = int(m.group(1) or 0)
        mi = int(m.group(2) or 0)
        s = int(m.group(3) or 0)
        secs = h * 3600 + mi * 60 + s
        if secs >= 10:
            return raw, secs
    return None, None


def _parse_speaker_line(line: str) -> tuple[str | None, str, str] | None:
    stripped = line.strip()
    m = _SPEAKER_LINE_RE.match(stripped)
    if not m:
        return None
    badge, name, ts = m.groups()
    name = re.sub(r"[ \t]+", " ", name).strip()
    # Reject accidental prose lines mistakenly matched before a timestamp
    if badge and badge.upper() in _STOP_BADGE_WORDS and badge.isupper() is False and badge.lower() not in {"ko"}:
        return None
    return badge, name, ts


_EMAIL_FROM_RE = re.compile(r"^\s*From:\s+\S", re.IGNORECASE | re.MULTILINE)
_EMAIL_HEADER_RE = re.compile(
    r"^\s*(?:From|To|Cc|Bcc|Subject|Sent|Date):\s+\S",
    re.IGNORECASE | re.MULTILINE,
)
_EMAIL_THREAD_HINT_RE = re.compile(
    r"\b(?:exported email thread|thread id:|in-reply-to:|message-id:)\b",
    re.IGNORECASE,
)


def _is_email_thread(texts: list[str]) -> bool:
    """Detect multi-message or exported email threads BEFORE meeting_transcript."""
    combined = "\n".join(texts)
    from_hits = len(_EMAIL_FROM_RE.findall(combined))
    header_hits = len(_EMAIL_HEADER_RE.findall(combined))
    if from_hits >= 2:
        return True
    if from_hits >= 1 and header_hits >= 4:
        return True
    if header_hits >= 3 and _EMAIL_THREAD_HINT_RE.search(combined):
        return True
    return False


def _strip_transcript_badges(pages: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Strip detached/attached 1-2 letter avatar badges (e.g. SA, KA, KC, Ko) from meeting transcripts."""
    if _is_email_thread([t for _, t in pages]):
        return pages
    badges: set[str] = set()
    speakers: set[str] = set()
    hits = 0
    for _pno, text in pages:
        for ln in text.splitlines():
            parsed = _parse_speaker_line(ln)
            if parsed:
                badge, name, _ts = parsed
                hits += 1
                speakers.add(name)
                if badge:
                    badges.add(badge.upper())
                parts = name.split()
                if len(parts) >= 2:
                    badges.add((parts[0][0] + parts[-1][0]).upper())

    if hits < 3 or len(speakers) < 2:
        return pages

    badges -= _STOP_BADGE_WORDS
    cleaned_pages: list[tuple[int, str]] = []
    for pno, text in pages:
        out_lines: list[str] = []
        for ln in text.splitlines():
            stripped = ln.strip()
            if stripped.upper() in badges:
                continue
            parsed = _parse_speaker_line(stripped)
            if parsed:
                _badge, name, ts = parsed
                out_lines.append(f"{name} {ts}")
            else:
                out_lines.append(ln)
        cleaned_text = _clean_text("\n".join(out_lines))
        if cleaned_text:
            cleaned_pages.append((pno, cleaned_text))
    return cleaned_pages


def _clean_md_table(raw_md: str) -> str:
    """Normalize PyMuPDF Markdown tables: join wrapped hyphenated IDs (AI-<br>01 -> AI-01) and collapse <br>."""
    cleaned_rows: list[str] = []
    for line in (raw_md or "").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("|") and s.endswith("|"):
            cells = s[1:-1].split("|")
            norm_cells: list[str] = []
            for cell in cells:
                c = re.sub(r"-\s*<br\s*/?>\s*", "-", cell, flags=re.IGNORECASE)
                c = re.sub(r"<br\s*/?>", " ", c, flags=re.IGNORECASE)
                c = re.sub(r"[ \t]+", " ", c).strip()
                norm_cells.append(c)
            cleaned_rows.append("| " + " | ".join(norm_cells) + " |")
        else:
            cleaned_rows.append(s)
    return "\n".join(cleaned_rows)


def _extract_page_with_tables(page: Any) -> str:
    """Extract PDF page text preserving tables inline as Markdown without duplicating rows."""
    try:
        table_finder = page.find_tables()
        tables = getattr(table_finder, "tables", None) or []
    except Exception:
        return page.get_text("text", sort=True) or ""

    kept_tables: list[tuple[tuple[float, float, float, float], str]] = []
    for tbl in tables:
        try:
            bbox = tuple(float(v) for v in tbl.bbox)
            rows = tbl.extract() or []
            col_count = max((len(r) for r in rows), default=0)
            if len(rows) < 2 or col_count < 2:
                continue
            md = _clean_md_table(tbl.to_markdown() or "")
            if md:
                kept_tables.append((bbox, md))
        except Exception:
            continue

    if not kept_tables:
        return page.get_text("text", sort=True) or ""

    def _inside_table(bx0: float, by0: float, bx1: float, by1: float) -> bool:
        cx = (bx0 + bx1) / 2.0
        cy = (by0 + by1) / 2.0
        for (tx0, ty0, tx1, ty1), _ in kept_tables:
            if (tx0 - 2.0) <= cx <= (tx1 + 2.0) and (ty0 - 2.0) <= cy <= (ty1 + 2.0):
                return True
        return False

    items: list[tuple[float, float, bool, str]] = []
    for (tx0, ty0, _tx1, _ty1), md in kept_tables:
        items.append((ty0, tx0, True, md))

    try:
        blocks = page.get_text("blocks", sort=True) or []
    except Exception:
        return page.get_text("text", sort=True) or ""

    for blk in blocks:
        if len(blk) < 7 or blk[6] != 0:
            continue
        bx0, by0, bx1, by1, btext = float(blk[0]), float(blk[1]), float(blk[2]), float(blk[3]), str(blk[4] or "")
        if not btext.strip():
            continue
        if _inside_table(bx0, by0, bx1, by1):
            continue
        items.append((by0, bx0, False, btext.strip()))

    items.sort(key=lambda it: (round(it[0], 1), round(it[1], 1)))
    parts: list[str] = []
    for _y, _x, is_tbl, content in items:
        if is_tbl:
            parts.append("\n" + content + "\n")
        else:
            parts.append(content)
    return "\n".join(parts)


def extract_pages(file_bytes: bytes, filename: str) -> list[tuple[int, str]]:
    """Extract (page_number, text) tuples from a PDF (PyMuPDF table-aware Markdown, pypdf fallback) or TXT."""
    lower = filename.lower()
    if lower.endswith(".pdf"):
        pages: list[tuple[int, str]] = []
        if pymupdf is not None:
            try:
                with pymupdf.open(stream=file_bytes, filetype="pdf") as doc:
                    if doc.is_encrypted:
                        raise DocumentExtractionError(
                            "Encrypted PDFs are not supported. Please upload an unlocked PDF."
                        )
                    for idx, page in enumerate(doc, start=1):
                        raw = _extract_page_with_tables(page)
                        cleaned = _clean_text(raw)
                        if cleaned:
                            pages.append((idx, cleaned))
            except DocumentExtractionError:
                raise
            except Exception:
                pages = []

        if not pages:
            try:
                reader = PdfReader(io.BytesIO(file_bytes))
                if reader.is_encrypted:
                    raise DocumentExtractionError(
                        "Encrypted PDFs are not supported. Please upload an unlocked PDF."
                    )
            except DocumentExtractionError:
                raise
            except Exception as exc:
                raise DocumentExtractionError(f"Could not parse PDF file: {exc}") from exc

            for idx, page in enumerate(reader.pages, start=1):
                raw = page.extract_text() or ""
                cleaned = _clean_text(raw)
                if cleaned:
                    pages.append((idx, cleaned))

        if not pages:
            raise DocumentExtractionError(
                "No extractable text found in PDF. It appears to be empty or scanned (image-only)."
            )
        return _strip_transcript_badges(pages)

    if lower.endswith(".txt"):
        decoded = None
        for encoding in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                decoded = file_bytes.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        if decoded is None:
            raise DocumentExtractionError("Could not decode text file as UTF-8.")
        cleaned = _clean_text(decoded)
        if not cleaned:
            raise DocumentExtractionError("Uploaded text file is empty.")
        return _strip_transcript_badges([(1, cleaned)])

    raise DocumentExtractionError("Only .pdf and .txt files are supported.")


def build_parsed_document(pages: list[tuple[int, str]], filename: str) -> dict[str, Any]:
    """Build structured parsed.json data with verbatim metadata and [Page X of N] markers."""
    total_pages = max((p for p, _ in pages), default=len(pages) or 1)
    speaker_counts: dict[str, int] = {}
    speaker_order: list[str] = []
    total_hits = 0
    last_ts: str | None = None
    last_ts_secs = -1

    for _pno, text in pages:
        for ln in text.splitlines():
            parsed = _parse_speaker_line(ln)
            if parsed:
                _badge, name, ts = parsed
                total_hits += 1
                if name not in speaker_counts:
                    speaker_counts[name] = 0
                    speaker_order.append(name)
                speaker_counts[name] += 1
                secs = _parse_ts_seconds(ts)
                if secs >= last_ts_secs:
                    last_ts_secs = secs
                    last_ts = ts

    # Strict doc_type priority: email_thread -> meeting_transcript -> document
    is_email = _is_email_thread([text for _, text in pages])
    if is_email:
        doc_type = "email_thread"
        is_transcript = False
        speaker_order = []
        speaker_counts = {}
        last_ts = None
        last_ts_secs = -1
    else:
        is_transcript = total_hits >= 3 and len(speaker_order) >= 2
        doc_type = "meeting_transcript" if is_transcript else "document"

    header_lines: list[str] = []
    if pages:
        for ln in pages[0][1].splitlines():
            s = ln.strip()
            if not s:
                continue
            if is_transcript and _parse_speaker_line(s):
                break
            header_lines.append(s)
            if len(header_lines) >= 5:
                break
    header_text = " | ".join(header_lines)[:320] if header_lines else filename
    header_duration, header_duration_secs = (
        _parse_duration_header(header_text) if is_transcript else (None, None)
    )
    cutoff_warning = None
    if (
        is_transcript
        and header_duration
        and header_duration_secs is not None
        and last_ts
        and last_ts_secs >= 0
        and header_duration_secs - last_ts_secs >= 60
    ):
        cutoff_warning = (
            f"Recording header duration is {header_duration}, "
            f"but the last transcript timestamp is {last_ts} (transcript ends earlier than header duration)."
        )

    speakers_summary = [
        f"{name} ({speaker_counts[name]} turn{'s' if speaker_counts[name] != 1 else ''})"
        for name in speaker_order
    ]
    speaker_str = ", ".join(speakers_summary) if speakers_summary else "None detected"
    meta_block = (
        f"FILENAME: {filename}\n"
        f"TOTAL_PAGES: {total_pages}\n"
        f"DOCUMENT_TYPE: {doc_type}\n"
        f"HEADER: {header_text}\n"
    )
    if is_transcript:
        meta_block += (
            f"DETECTED_SPEAKERS (speaking turns only; other non-speaking people may be named in the text): {speaker_str}\n"
        )
        if header_duration:
            meta_block += f"HEADER_DURATION: {header_duration}\n"
        if last_ts:
            meta_block += f"LAST_TIMESTAMP: {last_ts}\n"
        if cutoff_warning:
            meta_block += f"TRANSCRIPT_GAP_NOTE: {cutoff_warning}\n"

    body = "\n\n".join(
        f"--- [Page {pno} of {total_pages}] ---\n{text}"
        for pno, text in pages
    )
    return {
        "filename": filename,
        "total_pages": total_pages,
        "doc_type": doc_type,
        "header": header_text,
        "speakers": speaker_order if is_transcript else [],
        "speakers_summary": speakers_summary if is_transcript else [],
        "header_duration": header_duration if is_transcript else None,
        "last_timestamp": last_ts if is_transcript else None,
        "cutoff_warning": cutoff_warning if is_transcript else None,
        "pages": [{"page": pno, "text": text} for pno, text in pages],
        "full_text": f"{meta_block}\n{body}",
    }


def _parsed_path(user_id: int, doc_id: int) -> Path:
    return get_user_storage_dir(user_id) / "parsed" / f"{doc_id}.json"


def save_parsed_document(user_id: int, doc_id: int, parsed_doc: dict[str, Any]) -> Path:
    """Persist per-document parsed.json sidecar with full page markers and metadata."""
    target = _parsed_path(user_id, doc_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(parsed_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def load_parsed_document(user_id: int, doc_id: int) -> dict[str, Any] | None:
    """Load per-document parsed.json sidecar if present."""
    target = _parsed_path(user_id, doc_id)
    if not target.is_file():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def chunk_pages(
    pages: list[tuple[int, str]],
    doc_id: int,
    user_id: int,
    filename: str,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[dict[str, Any]]:
    """Use speaker-turn chunking (2-turn overlap) for transcripts; page-aware chunking otherwise."""
    parsed = build_parsed_document(pages, filename)
    chunks: list[dict[str, Any]] = []

    if parsed["doc_type"] == "meeting_transcript":
        max_chars = max(1800, chunk_size or 1800)
        overlap_turns = 2
        doc_header = (
            f"Document: {filename} | Total pages: {parsed['total_pages']} | "
            f"Type: meeting_transcript | Speakers: {', '.join(parsed['speakers'])}\n"
        )
        turns: list[tuple[int, str]] = []
        current_page = 1
        current_lines: list[str] = []

        for page_num, text in pages:
            for line in text.splitlines():
                if _parse_speaker_line(line) and current_lines:
                    turns.append((current_page, "\n".join(current_lines)))
                    current_lines = [line]
                    current_page = page_num
                else:
                    if not current_lines:
                        current_page = page_num
                    current_lines.append(line)
        if current_lines:
            turns.append((current_page, "\n".join(current_lines)))

        buf: list[tuple[int, str]] = []
        buf_len = 0
        for pno, turn_text in turns:
            entry = f"[p. {pno}] {turn_text}"
            if buf and buf_len + len(entry) > max_chars:
                chunks.append(
                    {
                        "doc_id": doc_id,
                        "user_id": user_id,
                        "filename": filename,
                        "page": buf[0][0],
                        "text": doc_header + "\n\n".join(item[1] for item in buf),
                    }
                )
                ov_buf: list[tuple[int, str]] = []
                ov_len = 0
                for item in reversed(buf[-overlap_turns:]):
                    if ov_len + len(item[1]) > max_chars // 2:
                        break
                    ov_buf.insert(0, item)
                    ov_len += len(item[1])
                buf, buf_len = ov_buf, ov_len
            buf.append((pno, entry))
            buf_len += len(entry)

        if buf:
            chunks.append(
                {
                    "doc_id": doc_id,
                    "user_id": user_id,
                    "filename": filename,
                    "page": buf[0][0],
                    "text": doc_header + "\n\n".join(item[1] for item in buf),
                }
            )
        return chunks

    if parsed["doc_type"] == "email_thread":
        max_chars = max(1400, chunk_size or 1400)
        doc_header = (
            f"Document: {filename} | Total pages: {parsed['total_pages']} | Type: email_thread\n"
        )
        msg_blocks: list[tuple[int, str]] = []
        cur_page = 1
        cur_lines: list[str] = []
        for page_num, text in pages:
            for line in text.splitlines():
                if _EMAIL_FROM_RE.match(line) and cur_lines:
                    msg_blocks.append((cur_page, "\n".join(cur_lines).strip()))
                    cur_lines = [line]
                    cur_page = page_num
                else:
                    if not cur_lines:
                        cur_page = page_num
                    cur_lines.append(line)
        if cur_lines:
            msg_blocks.append((cur_page, "\n".join(cur_lines).strip()))

        buf: list[tuple[int, str]] = []
        buf_len = 0
        for pno, mtext in msg_blocks:
            if not mtext:
                continue
            entry = f"[p. {pno}] {mtext}"
            if buf and buf_len + len(entry) > max_chars:
                chunks.append(
                    {
                        "doc_id": doc_id,
                        "user_id": user_id,
                        "filename": filename,
                        "page": buf[0][0],
                        "text": doc_header + "\n\n".join(x[1] for x in buf),
                    }
                )
                buf, buf_len = [], 0
            buf.append((pno, entry))
            buf_len += len(entry)
        if buf:
            chunks.append(
                {
                    "doc_id": doc_id,
                    "user_id": user_id,
                    "filename": filename,
                    "page": buf[0][0],
                    "text": doc_header + "\n\n".join(x[1] for x in buf),
                }
            )
        return chunks

    size = chunk_size or settings.CHUNK_SIZE
    ov = overlap if overlap is not None else settings.CHUNK_OVERLAP
    step = max(1, size - ov)

    # Table-aware page chunking: keep Markdown tables intact without splitting mid-row.
    for page_num, text in pages:
        if "|" in text and "| ---" in text:
            blocks: list[str] = []
            cur: list[str] = []
            in_tbl = False
            for line in text.splitlines():
                is_tbl_line = line.strip().startswith("|") and line.strip().endswith("|")
                if is_tbl_line != in_tbl and cur:
                    blocks.append("\n".join(cur).strip())
                    cur = []
                in_tbl = is_tbl_line
                cur.append(line)
            if cur:
                blocks.append("\n".join(cur).strip())

            buf_parts: list[str] = []
            buf_len = 0
            max_tbl_chunk = max(size, 1800)
            for blk in blocks:
                if not blk:
                    continue
                is_tbl = blk.startswith("|")
                limit = max_tbl_chunk if is_tbl else size
                if buf_parts and buf_len + len(blk) + 2 > limit:
                    chunks.append(
                        {
                            "doc_id": doc_id,
                            "user_id": user_id,
                            "filename": filename,
                            "page": page_num,
                            "text": f"[Page {page_num}] " + "\n\n".join(buf_parts),
                        }
                    )
                    buf_parts, buf_len = [], 0
                buf_parts.append(blk)
                buf_len += len(blk) + 2
            if buf_parts:
                chunks.append(
                    {
                        "doc_id": doc_id,
                        "user_id": user_id,
                        "filename": filename,
                        "page": page_num,
                        "text": f"[Page {page_num}] " + "\n\n".join(buf_parts),
                    }
                )
            continue

        start = 0
        length = len(text)
        while start < length:
            end = min(length, start + size)
            segment = text[start:end].strip()
            if segment:
                chunks.append(
                    {
                        "doc_id": doc_id,
                        "user_id": user_id,
                        "filename": filename,
                        "page": page_num,
                        "text": f"[Page {page_num}] {segment}",
                    }
                )
            if end >= length:
                break
            start += step
    return chunks


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed a list of strings in batches of 40 via local Ollama /api/embed."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    url = f"{settings.ollama_base_url}/api/embed"
    model = settings.OLLAMA_EMBEDDING_MODEL
    batch_size = settings.EMBEDDING_BATCH_SIZE
    all_vectors: list[list[float]] = []

    try:
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = requests.post(
                url,
                json={"model": model, "input": batch},
                timeout=settings.OLLAMA_TIMEOUT_SECONDS,
            )
            if resp.status_code == 404:
                raise EmbeddingError(
                    f"Ollama embedding model '{model}' was not found. "
                    f"Run: ollama pull {model}",
                    status_code=503,
                )
            if resp.status_code != 200:
                detail = resp.text[:300]
                try:
                    detail = resp.json().get("error", detail)
                except Exception:
                    pass
                raise EmbeddingError(
                    f"Ollama embedding error ({resp.status_code}): {detail}",
                    status_code=502,
                )

            data = resp.json()
            embeddings = data.get("embeddings")
            if not embeddings or not isinstance(embeddings, list):
                raise EmbeddingError("Ollama returned no embedding vectors.", status_code=502)
            for vec in embeddings:
                if not vec:
                    raise EmbeddingError("Ollama returned an empty embedding vector.", status_code=502)
                all_vectors.append([float(v) for v in vec])
    except EmbeddingError:
        raise
    except requests.ConnectionError as exc:
        raise EmbeddingError(
            f"Cannot connect to Ollama at {settings.ollama_base_url}. "
            "Make sure Ollama is installed and running (ollama serve).",
            status_code=503,
        ) from exc
    except requests.Timeout as exc:
        raise EmbeddingError(
            f"Ollama embedding request timed out after {settings.OLLAMA_TIMEOUT_SECONDS}s.",
            status_code=504,
        ) from exc
    except Exception as exc:
        raise EmbeddingError(f"Failed to generate Ollama embeddings: {exc}", status_code=502) from exc

    return np.asarray(all_vectors, dtype=np.float32)


def _load_chunks_unlocked(user_id: int) -> list[dict[str, Any]]:
    """Read only chunks.json without loading vectors.npy."""
    cp = _chunks_path(user_id)
    if not cp.exists():
        return []
    try:
        chunks = json.loads(cp.read_text(encoding="utf-8"))
        return chunks if isinstance(chunks, list) else []
    except Exception:
        return []


def _load_index_unlocked(user_id: int) -> tuple[list[dict[str, Any]], np.ndarray]:
    cp = _chunks_path(user_id)
    vp = _vectors_path(user_id)
    if not cp.exists() or not vp.exists():
        return [], np.empty((0, 0), dtype=np.float32)

    try:
        chunks = json.loads(cp.read_text(encoding="utf-8"))
        vectors = np.load(vp)
        if not isinstance(chunks, list) or vectors.ndim != 2 or len(chunks) != vectors.shape[0]:
            return [], np.empty((0, 0), dtype=np.float32)
        return chunks, vectors.astype(np.float32, copy=False)
    except Exception:
        return [], np.empty((0, 0), dtype=np.float32)


def _save_index_unlocked(user_id: int, chunks: list[dict[str, Any]], vectors: np.ndarray) -> None:
    cp = _chunks_path(user_id)
    vp = _vectors_path(user_id)
    if not chunks or vectors.size == 0:
        if cp.exists():
            cp.unlink()
        if vp.exists():
            vp.unlink()
        return

    cp.write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    np.save(vp, vectors.astype(np.float32, copy=False))


def add_document_vectors(
    user_id: int,
    new_chunks: list[dict[str, Any]],
    new_vectors: np.ndarray,
) -> None:
    """Append chunks and vectors to a user's persistent local vector index."""
    if not new_chunks or new_vectors.size == 0:
        return
    if len(new_chunks) != new_vectors.shape[0]:
        raise ValueError("Chunk count does not match vector count.")

    lock = _get_user_lock(user_id)
    with lock:
        existing_chunks, existing_vectors = _load_index_unlocked(user_id)
        if existing_vectors.size > 0 and existing_vectors.shape[1] == new_vectors.shape[1]:
            merged_vectors = np.vstack([existing_vectors, new_vectors.astype(np.float32)])
            merged_chunks = existing_chunks + new_chunks
        elif existing_vectors.size == 0:
            merged_vectors = new_vectors.astype(np.float32)
            merged_chunks = list(new_chunks)
        else:
            raise ValueError(
                f"Embedding dimension mismatch: existing index has {existing_vectors.shape[1]} "
                f"dims, new vectors have {new_vectors.shape[1]} dims. "
                "Delete older documents and re-upload them to re-index with Ollama."
            )
        _save_index_unlocked(user_id, merged_chunks, merged_vectors)


def delete_document_vectors(user_id: int, doc_id: int) -> int:
    """Remove all chunks/vectors belonging to doc_id. Returns count removed."""
    lock = _get_user_lock(user_id)
    with lock:
        chunks, vectors = _load_index_unlocked(user_id)
        if not chunks:
            return 0
        keep_indices = [i for i, chunk in enumerate(chunks) if chunk.get("doc_id") != doc_id]
        removed = len(chunks) - len(keep_indices)
        if removed == 0:
            return 0
        new_chunks = [chunks[i] for i in keep_indices]
        new_vectors = vectors[keep_indices] if keep_indices else np.empty((0, 0), dtype=np.float32)
        _save_index_unlocked(user_id, new_chunks, new_vectors)
        return removed


def save_uploaded_file(user_id: int, doc_id: int, filename: str, file_bytes: bytes) -> Path:
    """Persist the raw uploaded document under backend/storage/user_{user_id}/uploads/."""
    safe_name = Path(filename).name.replace(" ", "_")
    uploads_dir = get_user_storage_dir(user_id) / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    target = uploads_dir / f"{doc_id}_{safe_name}"
    target.write_bytes(file_bytes)
    return target


def delete_uploaded_file(user_id: int, doc_id: int) -> None:
    """Remove any raw uploaded file and parsed.json sidecar matching doc_id from user storage."""
    uploads_dir = get_user_storage_dir(user_id) / "uploads"
    if uploads_dir.exists():
        prefix = f"{doc_id}_"
        for item in uploads_dir.iterdir():
            if item.is_file() and item.name.startswith(prefix):
                item.unlink(missing_ok=True)
    parsed_file = _parsed_path(user_id, doc_id)
    if parsed_file.exists():
        parsed_file.unlink(missing_ok=True)


def has_indexed_vectors(user_id: int) -> bool:
    """Return True if the user has at least one persisted vector."""
    lock = _get_user_lock(user_id)
    with lock:
        chunks, vectors = _load_index_unlocked(user_id)
        return bool(chunks) and vectors.size > 0


def _cosine_search_arrays(
    chunks_snapshot: list[dict[str, Any]],
    vectors_snapshot: np.ndarray,
    query: str,
    top_k: int | None = None,
    min_score: float | None = None,
    doc_ids: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Run cosine similarity search against an in-memory (chunks, vectors) pair."""
    if not chunks_snapshot or vectors_snapshot.size == 0:
        return []
    if doc_ids is not None:
        keep = [i for i, c in enumerate(chunks_snapshot) if c.get("doc_id") in doc_ids]
        if not keep:
            return []
        chunks_snapshot = [chunks_snapshot[i] for i in keep]
        vectors_snapshot = vectors_snapshot[keep]
    k = top_k or settings.RAG_TOP_K
    threshold = min_score if min_score is not None else settings.RAG_MIN_SCORE

    query_vec_arr = embed_texts([query])
    if query_vec_arr.size == 0:
        return []
    query_vec = query_vec_arr[0]

    if query_vec.shape[0] != vectors_snapshot.shape[1]:
        raise EmbeddingError(
            f"Your indexed documents use {vectors_snapshot.shape[1]}-dim vectors, "
            f"but '{settings.OLLAMA_EMBEDDING_MODEL}' produces {query_vec.shape[0]}-dim vectors. "
            "Please delete and re-upload your documents to re-index with Ollama.",
            status_code=400,
        )

    vec_norms = np.linalg.norm(vectors_snapshot, axis=1)
    q_norm = float(np.linalg.norm(query_vec))
    if q_norm == 0.0:
        return []

    denom = np.where(vec_norms == 0.0, 1e-12, vec_norms * q_norm)
    scores = (vectors_snapshot @ query_vec) / denom

    ranked_indices = np.argsort(scores)[::-1]
    results: list[dict[str, Any]] = []
    for idx in ranked_indices:
        score = float(scores[idx])
        if score < threshold:
            break
        chunk = chunks_snapshot[int(idx)]
        raw_text = str(chunk.get("text", ""))
        excerpt = _PAGE_PREFIX_RE.sub("", raw_text)
        if len(excerpt) > 320:
            excerpt = excerpt[:317].rstrip() + "..."
        results.append(
            {
                "document_name": str(chunk.get("filename", "Unknown")),
                "page": int(chunk.get("page", 1)),
                "score": round(score, 4),
                "excerpt": excerpt,
                "full_text": raw_text,
            }
        )
        if len(results) >= k:
            break
    return results


def stitch_chunks_to_pages(
    chunks: list[dict[str, Any]],
    doc_ids: set[int] | None = None,
    doc_name_map: dict[int, str] | None = None,
) -> list[dict[str, Any]]:
    """Reconstruct ordered page text from overlapping [Page N]-prefixed chunks."""
    indexed: list[tuple[int, int, int, dict[str, Any]]] = []
    for pos, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            continue
        raw_doc_id = chunk.get("doc_id")
        try:
            c_doc_id = int(raw_doc_id) if raw_doc_id is not None else -1
        except (TypeError, ValueError):
            c_doc_id = -1
        if doc_ids is not None and c_doc_id not in doc_ids:
            continue
        try:
            page_num = max(1, int(chunk.get("page", 1) or 1))
        except (TypeError, ValueError):
            page_num = 1
        indexed.append((c_doc_id, page_num, pos, chunk))

    if not indexed:
        return []

    indexed.sort(key=lambda item: (item[0], item[1], item[2]))

    min_ov = min(16, max(1, settings.CHUNK_OVERLAP))
    grouped: dict[tuple[int, str, int], list[str]] = {}

    for c_doc_id, page_num, _pos, chunk in indexed:
        doc_name = str(
            chunk.get("filename")
            or chunk.get("document_name")
            or (doc_name_map.get(c_doc_id) if doc_name_map else None)
            or "Unknown"
        )
        # Strip the "[Page N] " prefix written by chunk_pages() so overlap matching works
        raw_text = str(chunk.get("text", ""))
        text = _PAGE_PREFIX_RE.sub("", raw_text).strip()
        if not text:
            continue

        key = (c_doc_id, doc_name, page_num)
        parts = grouped.setdefault(key, [])
        if not parts:
            parts.append(text)
            continue

        prev = parts[-1]
        if prev.endswith(text):
            continue

        max_ov = min(len(prev), len(text), settings.CHUNK_OVERLAP + 50)
        overlap = 0
        if settings.CHUNK_OVERLAP > 0 and max_ov >= min_ov:
            for k in range(max_ov, min_ov - 1, -1):
                if prev.endswith(text[:k]):
                    overlap = k
                    break

        if overlap > 0:
            tail = text[overlap:]
            if tail:
                # Direct concat preserves mid-word splits and original spacing after overlap
                parts[-1] = prev + tail
        else:
            parts.append(text)

    pages: list[dict[str, Any]] = []
    for (_c_doc_id, doc_name, page_num), texts in grouped.items():
        combined = " ".join(texts).strip()
        if not combined:
            continue
        excerpt = combined[:317].rstrip() + "..." if len(combined) > 320 else combined
        pages.append(
            {
                "document_name": doc_name,
                "page": page_num,
                "score": 1.0,
                "excerpt": excerpt,
                "full_text": combined,
            }
        )
    return pages


def get_full_doc_pages(
    user_id: int,
    doc_ids: set[int] | None = None,
    doc_name_map: dict[int, str] | None = None,
) -> list[dict[str, Any]]:
    """Thread-safely load chunks.json for a user and reconstruct full pages."""
    lock = _get_user_lock(user_id)
    with lock:
        chunks = _load_chunks_unlocked(user_id)
    return stitch_chunks_to_pages(chunks, doc_ids=doc_ids, doc_name_map=doc_name_map)


_SPEAKER_TS_RE = re.compile(
    r"^[ \t]*([A-Z][A-Za-z']+(?:[ \t]+[A-Z][A-Za-z']*){1,3})[ \t]+(\d{1,2}:\d{2}(?::\d{2})?)[ \t]*$",
    re.MULTILINE,
)


def extract_transcript_info_from_chunks(
    chunks: list[dict[str, Any]],
    doc_id: int | None = None,
) -> dict[str, Any] | None:
    """Generically detect meeting recording transcripts (Teams/Zoom/Meet) and extract exact speakers."""
    if not chunks:
        return None
    pool = (
        [c for c in chunks if c.get("doc_id") == doc_id]
        if doc_id is not None
        else list(chunks)
    )
    if not pool:
        return None
    if _is_email_thread([str(c.get("text", "")) for c in pool]):
        return None

    speaker_counts: dict[str, int] = {}
    speaker_order: list[str] = []
    total_hits = 0
    last_ts: str | None = None
    last_ts_secs = -1
    for c in pool:
        raw = _PAGE_PREFIX_RE.sub("", str(c.get("text", "")))
        for ln in raw.splitlines():
            parsed = _parse_speaker_line(ln)
            if parsed:
                _badge, name, ts = parsed
                total_hits += 1
                if name not in speaker_counts:
                    speaker_counts[name] = 0
                    speaker_order.append(name)
                speaker_counts[name] += 1
                secs = _parse_ts_seconds(ts)
                if secs >= last_ts_secs:
                    last_ts_secs = secs
                    last_ts = ts

    # Require at least 3 speaker-timestamp lines to classify as a meeting transcript
    if total_hits < 3 or len(speaker_order) < 2:
        return None

    first_raw = _PAGE_PREFIX_RE.sub("", str(pool[0].get("text", "")))
    header_lines = [
        ln.strip()
        for ln in first_raw.splitlines()
        if ln.strip() and not ln.strip().startswith("Document: ")
    ]
    # Keep lines before the first speaker line as title/date/duration metadata
    meta_lines: list[str] = []
    for ln in header_lines:
        if _parse_speaker_line(ln) or ln.startswith("[p. "):
            break
        meta_lines.append(ln)
        if len(meta_lines) >= 4:
            break

    total_pages = max((int(c.get("page", 1)) for c in pool), default=1)
    filename = str(pool[0].get("filename", "Unknown"))
    header_text = " | ".join(meta_lines)[:300] if meta_lines else filename
    header_duration, header_duration_secs = _parse_duration_header(header_text)
    cutoff_warning = None
    if (
        header_duration
        and header_duration_secs is not None
        and last_ts
        and last_ts_secs >= 0
        and header_duration_secs - last_ts_secs >= 60
    ):
        cutoff_warning = (
            f"Recording header duration is {header_duration}, "
            f"but the last transcript timestamp is {last_ts} (transcript ends earlier than header duration)."
        )
    speakers_summary = [
        f"{name} ({speaker_counts[name]} turn{'s' if speaker_counts[name] != 1 else ''})"
        for name in speaker_order
    ]

    return {
        "filename": filename,
        "total_pages": total_pages,
        "header": header_text,
        "speakers": speaker_order,
        "speakers_summary": speakers_summary,
        "header_duration": header_duration,
        "last_timestamp": last_ts,
        "cutoff_warning": cutoff_warning,
    }


def get_transcript_info(user_id: int, doc_id: int | None = None) -> dict[str, Any] | None:
    """Thread-safely return meeting transcript metadata (prefers clean parsed.json sidecar)."""
    if doc_id is not None:
        parsed = load_parsed_document(user_id, doc_id)
        if parsed is not None:
            if parsed.get("doc_type") != "meeting_transcript":
                return None
            return {
                "filename": parsed["filename"],
                "total_pages": parsed["total_pages"],
                "header": parsed["header"],
                "speakers": parsed["speakers"],
                "speakers_summary": parsed["speakers_summary"],
                "header_duration": parsed.get("header_duration"),
                "last_timestamp": parsed.get("last_timestamp"),
                "cutoff_warning": parsed.get("cutoff_warning"),
            }
    lock = _get_user_lock(user_id)
    with lock:
        chunks = _load_chunks_unlocked(user_id)
    return extract_transcript_info_from_chunks(chunks, doc_id=doc_id)


def extract_sections_from_chunks(
    chunks: list[dict[str, Any]],
    doc_id: int | None = None,
    max_section_chars: int = 1800,
) -> dict[str, Any] | None:
    """Group a document's chunks by detected major headings (Unit/Chapter/Section/Module/Part).

    Returns {"filename", "total_pages", "sections": [...]} when >= 2 sections are detected,
    otherwise None so callers fall back to stitched full-page/overview retrieval.
    """
    if not chunks:
        return None
    if doc_id is not None:
        pool = [c for c in chunks if c.get("doc_id") == doc_id]
        if not pool:
            return None
    else:
        pool = list(chunks)

    total_pages = max((int(c.get("page", 1)) for c in pool), default=1)
    filename = str(pool[0].get("filename", "Unknown"))

    # 1. Explicit Unit / Chapter / Section / Module / Part headings (study notes, handbooks, books)
    heading_re = re.compile(
        r"^\s*((UNIT|CHAPTER|SECTION|MODULE|PART)\s+(\d+)\s*[:.\-–—]?\s*[^\n]{0,80})$",
        re.IGNORECASE | re.MULTILINE,
    )
    heading_by_key: dict[tuple[str, int], tuple[int, int, str]] = {}
    for idx, c in enumerate(pool):
        page = int(c.get("page", 1))
        raw = _PAGE_PREFIX_RE.sub("", str(c.get("text", "")))
        for m in heading_re.finditer(raw):
            title = re.sub(r"\s+", " ", m.group(1)).strip(" -–—:.")
            kind = m.group(2).lower()
            num = int(m.group(3))
            key = (kind, num)
            prev = heading_by_key.get(key)
            # Prefer real body headings over Page 1 Table of Contents duplicates
            if (
                prev is None
                or (prev[0] == 1 and page > 1 and total_pages > 2)
                or (prev[0] == page and len(title) > len(prev[2]))
            ):
                heading_by_key[key] = (page, idx, title)

    # 2. Fallback: Roman-numeral section headings (IEEE / academic research papers)
    if len(heading_by_key) < 2:
        roman_map = {
            "I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6,
            "VII": 7, "VIII": 8, "IX": 9, "X": 10, "XI": 11, "XII": 12,
        }
        roman_re = re.compile(
            r"^\s*((I|II|III|IV|V|VI|VII|VIII|IX|X|XI|XII)\.\s+[A-Z][A-Za-z0-9 ,:&/\-]{2,65})\s*$",
            re.MULTILINE,
        )
        roman_hits: dict[tuple[str, int], tuple[int, int, str]] = {}
        for idx, c in enumerate(pool):
            page = int(c.get("page", 1))
            raw = _PAGE_PREFIX_RE.sub("", str(c.get("text", "")))
            for m in roman_re.finditer(raw):
                title = re.sub(r"\s+", " ", m.group(1)).strip(" -–—:.")
                num = roman_map[m.group(2)]
                key = ("roman", num)
                if key not in roman_hits:
                    roman_hits[key] = (page, idx, title)
        if len(roman_hits) >= 2:
            heading_by_key = roman_hits

    sorted_headings = sorted(
        ((k[0], k[1], v[0], v[1], v[2]) for k, v in heading_by_key.items()),
        key=lambda x: (x[2], x[3], x[1]),
    )
    if len(sorted_headings) < 2:
        return None

    sections: list[dict[str, Any]] = []
    for i, (_kind, _num, start_p, start_idx, title) in enumerate(sorted_headings):
        end_p = sorted_headings[i + 1][2] if i + 1 < len(sorted_headings) else total_pages
        end_idx = sorted_headings[i + 1][3] if i + 1 < len(sorted_headings) else len(pool)
        next_title = sorted_headings[i + 1][4] if i + 1 < len(sorted_headings) else None
        end_p = max(start_p, end_p)
        span_chunks = pool[start_idx : max(start_idx + 1, end_idx + 1)]

        text_parts: list[str] = []
        used = 0
        for ci, c in enumerate(span_chunks):
            part = str(c.get("text", "")).strip()
            if not part:
                continue
            # Trim bleed from previous section before this heading
            if ci == 0:
                pos = part.lower().find(title.lower()[:20])
                if pos > 0:
                    part = part[pos:].strip()
            # Trim bleed into next section after the next heading
            if next_title and ci == len(span_chunks) - 1 and start_idx + ci >= end_idx:
                npos = part.lower().find(next_title.lower()[:20])
                if npos > 0:
                    part = part[:npos].strip()
                elif start_idx + ci > end_idx:
                    continue
            if not part:
                continue
            remaining = max_section_chars - used
            if remaining <= 0:
                break
            if len(part) > remaining:
                text_parts.append(part[:remaining].rstrip())
                used += remaining
                break
            text_parts.append(part)
            used += len(part) + 2

        page_span = f"Page {start_p}" if start_p == end_p else f"Pages {start_p}–{end_p}"
        sections.append(
            {
                "title": title,
                "start_page": start_p,
                "end_page": end_p,
                "page_span": page_span,
                "text": "\n\n".join(text_parts),
            }
        )

    return {
        "filename": filename,
        "total_pages": total_pages,
        "sections": sections,
    }


def get_doc_sections(
    user_id: int,
    doc_id: int | None = None,
    max_section_chars: int = 1800,
) -> dict[str, Any] | None:
    """Thread-safely return heading-grouped sections for a persisted user document."""
    lock = _get_user_lock(user_id)
    with lock:
        chunks = _load_chunks_unlocked(user_id)
    return extract_sections_from_chunks(
        chunks, doc_id=doc_id, max_section_chars=max_section_chars
    )


def sample_overview_from_chunks(
    chunks: list[dict[str, Any]],
    doc_id: int | None = None,
    max_chunks: int = 4,
) -> list[dict[str, Any]]:
    """Evenly sample representative chunks from an in-memory chunk list."""
    if not chunks:
        return []
    if doc_id is not None:
        pool = [c for c in chunks if c.get("doc_id") == doc_id]
        if not pool:
            pool = list(chunks)
    else:
        pool = list(chunks)

    if len(pool) <= max_chunks:
        selected = pool
    else:
        step = (len(pool) - 1) / (max_chunks - 1)
        indices = sorted({round(i * step) for i in range(max_chunks)})
        selected = [pool[i] for i in indices]

    results: list[dict[str, Any]] = []
    for chunk in selected:
        raw_text = str(chunk.get("text", ""))
        excerpt = _PAGE_PREFIX_RE.sub("", raw_text)
        if len(excerpt) > 320:
            excerpt = excerpt[:317].rstrip() + "..."
        results.append(
            {
                "document_name": str(chunk.get("filename", "Unknown")),
                "page": int(chunk.get("page", 1)),
                "score": 1.0,
                "excerpt": excerpt,
                "full_text": raw_text,
            }
        )
    return results


def get_overview_chunks(
    user_id: int,
    doc_id: int | None = None,
    max_chunks: int = 4,
) -> list[dict[str, Any]]:
    """Return evenly spaced chunks across a persisted user document."""
    lock = _get_user_lock(user_id)
    with lock:
        chunks = _load_chunks_unlocked(user_id)
    return sample_overview_from_chunks(chunks, doc_id=doc_id, max_chunks=max_chunks)


def search_similar(
    user_id: int,
    query: str,
    top_k: int | None = None,
    min_score: float | None = None,
    doc_ids: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Embed query via Ollama and return top-k chunks passing cosine similarity threshold."""
    lock = _get_user_lock(user_id)
    with lock:
        chunks, vectors = _load_index_unlocked(user_id)
        if not chunks or vectors.size == 0:
            return []
        chunks_snapshot = list(chunks)
        vectors_snapshot = vectors.copy()

    return _cosine_search_arrays(
        chunks_snapshot,
        vectors_snapshot,
        query,
        top_k=top_k,
        min_score=min_score,
        doc_ids=doc_ids,
    )
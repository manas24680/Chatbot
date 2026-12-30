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

from app.config import STORAGE_DIR, settings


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


def extract_pages(file_bytes: bytes, filename: str) -> list[tuple[int, str]]:
    """Extract (page_number, text) tuples from a PDF or TXT file."""
    lower = filename.lower()
    if lower.endswith(".pdf"):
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

        pages: list[tuple[int, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            raw = page.extract_text() or ""
            cleaned = _clean_text(raw)
            if cleaned:
                pages.append((idx, cleaned))

        if not pages:
            raise DocumentExtractionError(
                "No extractable text found in PDF. It appears to be empty or scanned (image-only)."
            )
        return pages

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
        return [(1, cleaned)]

    raise DocumentExtractionError("Only .pdf and .txt files are supported.")


def chunk_pages(
    pages: list[tuple[int, str]],
    doc_id: int,
    user_id: int,
    filename: str,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[dict[str, Any]]:
    """Split extracted pages into overlapping character chunks retaining metadata."""
    size = chunk_size or settings.CHUNK_SIZE
    ov = overlap if overlap is not None else settings.CHUNK_OVERLAP
    step = max(1, size - ov)

    chunks: list[dict[str, Any]] = []
    for page_num, text in pages:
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
    """Remove any raw uploaded file matching doc_id from user storage."""
    uploads_dir = get_user_storage_dir(user_id) / "uploads"
    if not uploads_dir.exists():
        return
    prefix = f"{doc_id}_"
    for item in uploads_dir.iterdir():
        if item.is_file() and item.name.startswith(prefix):
            item.unlink(missing_ok=True)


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
        excerpt = re.sub(r"^\[Page \d+\]\s*", "", raw_text)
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
        excerpt = re.sub(r"^\[Page \d+\]\s*", "", raw_text)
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
        chunks, _vectors = _load_index_unlocked(user_id)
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

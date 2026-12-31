"""Knowledge Base document upload, listing, and deletion endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth import get_current_user
from app.config import settings
from app.database import get_db
from app.models import Document, User
from app.rag import (
    DocumentExtractionError,
    EmbeddingError,
    add_document_vectors,
    build_parsed_document,
    chunk_pages,
    delete_document_vectors,
    delete_uploaded_file,
    embed_texts,
    extract_pages,
    save_parsed_document,
    save_uploaded_file,
)
from app.schemas import DocumentOut

router = APIRouter(prefix="/api/documents", tags=["documents"])

ALLOWED_EXTENSIONS = {".pdf", ".txt"}


@router.post("/upload", response_model=DocumentOut, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentOut:
    filename = Path(file.filename or "").name.strip()
    if not filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing filename.",
        )

    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .pdf and .txt files are supported.",
        )

    file_bytes = await file.read()
    file_size = len(file_bytes)
    if file_size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )
    if file_size > settings.MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File exceeds the 10 MB maximum upload limit.",
        )

    # Validate extractable text before creating any DB row or calling Ollama
    try:
        pages = extract_pages(file_bytes, filename)
    except DocumentExtractionError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    # Create DB row first to obtain doc_id
    doc = Document(
        user_id=current_user.id,
        filename=filename,
        file_size_bytes=file_size,
        chunk_count=0,
        status="indexing",
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)

    try:
        chunks = chunk_pages(
            pages=pages,
            doc_id=doc.id,
            user_id=current_user.id,
            filename=filename,
        )
        if not chunks:
            raise DocumentExtractionError("Document yielded no indexable text chunks.")

        vectors = embed_texts([c["text"] for c in chunks])
        add_document_vectors(current_user.id, chunks, vectors)
        save_parsed_document(
            current_user.id, doc.id, build_parsed_document(pages, filename)
        )
        save_uploaded_file(current_user.id, doc.id, filename, file_bytes)

        doc.chunk_count = len(chunks)
        doc.status = "indexed"
        db.commit()
        db.refresh(doc)
        return DocumentOut.model_validate(doc)

    except DocumentExtractionError as exc:
        db.delete(doc)
        db.commit()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except EmbeddingError as exc:
        db.delete(doc)
        db.commit()
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except Exception as exc:
        delete_document_vectors(current_user.id, doc.id)
        delete_uploaded_file(current_user.id, doc.id)
        db.delete(doc)
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to index document: {exc}",
        ) from exc


@router.get("", response_model=list[DocumentOut])
def list_documents(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[DocumentOut]:
    docs = db.scalars(
        select(Document)
        .where(Document.user_id == current_user.id)
        .order_by(Document.uploaded_at.desc(), Document.id.desc())
    ).all()
    return [DocumentOut.model_validate(d) for d in docs]


@router.delete("/{doc_id}")
def delete_document(
    doc_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    doc = db.scalar(
        select(Document).where(Document.id == doc_id, Document.user_id == current_user.id)
    )
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    removed_chunks = delete_document_vectors(current_user.id, doc.id)
    delete_uploaded_file(current_user.id, doc.id)
    db.delete(doc)
    db.commit()
    return {"deleted": True, "doc_id": doc_id, "removed_chunks": removed_chunks}

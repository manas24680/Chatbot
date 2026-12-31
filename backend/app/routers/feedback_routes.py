"""User feedback endpoint supporting upsert per (query_log_id, user_id)."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.auth import get_current_user
from app.database import get_db
from app.models import QueryLog, User, UserFeedback
from app.schemas import FeedbackOut, FeedbackRequest

router = APIRouter(prefix="/api/feedback", tags=["feedback"])


@router.post("", response_model=FeedbackOut)
def submit_feedback(
    payload: FeedbackRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> FeedbackOut:
    query_log = db.scalar(
        select(QueryLog).where(
            QueryLog.id == payload.query_log_id,
            QueryLog.user_id == current_user.id,
        )
    )
    if query_log is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Query log not found.",
        )

    cleaned_comment = payload.comment.strip() if payload.comment else None
    if cleaned_comment == "":
        cleaned_comment = None

    existing = db.scalar(
        select(UserFeedback).where(
            UserFeedback.query_log_id == payload.query_log_id,
            UserFeedback.user_id == current_user.id,
        )
    )
    if existing is not None:
        existing.rating = payload.rating
        existing.comment = cleaned_comment
        existing.created_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(existing)
        return FeedbackOut.model_validate(existing)

    feedback = UserFeedback(
        query_log_id=payload.query_log_id,
        user_id=current_user.id,
        rating=payload.rating,
        comment=cleaned_comment,
    )
    db.add(feedback)
    db.commit()
    db.refresh(feedback)
    return FeedbackOut.model_validate(feedback)


@router.delete("/{query_log_id}")
def delete_feedback(
    query_log_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    """Remove the current user's feedback rating for a query turn."""
    existing = db.scalar(
        select(UserFeedback).where(
            UserFeedback.query_log_id == query_log_id,
            UserFeedback.user_id == current_user.id,
        )
    )
    if existing is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Feedback not found.",
        )
    db.delete(existing)
    db.commit()
    return {"deleted": True, "query_log_id": query_log_id}

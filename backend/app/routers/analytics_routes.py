"""SQL-aggregated analytics & recent logs endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import and_, case, func, select
from sqlalchemy.orm import Session

from app.auth import get_current_user
from app.database import get_db
from app.models import LatencyLog, QueryLog, User, UserFeedback
from app.schemas import AnalyticsResponse, RecentLogItem

router = APIRouter(prefix="/api/analytics", tags=["analytics"])


@router.get("", response_model=AnalyticsResponse)
def get_analytics(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AnalyticsResponse:
    # Query mode totals
    q_agg = db.execute(
        select(
            func.count(QueryLog.id),
            func.coalesce(func.sum(case((QueryLog.mode == "rag", 1), else_=0)), 0),
            func.coalesce(func.sum(case((QueryLog.mode == "general", 1), else_=0)), 0),
        ).where(QueryLog.user_id == current_user.id)
    ).one()
    total_queries = int(q_agg[0] or 0)
    rag_queries = int(q_agg[1] or 0)
    general_queries = int(q_agg[2] or 0)

    # Latency averages across successful calls
    lat_agg = db.execute(
        select(
            func.coalesce(func.avg(LatencyLog.retrieval_ms), 0.0),
            func.coalesce(func.avg(LatencyLog.llm_ms), 0.0),
            func.coalesce(func.avg(LatencyLog.total_latency_ms), 0.0),
        ).where(
            LatencyLog.user_id == current_user.id,
            LatencyLog.status_code == 200,
        )
    ).one()
    avg_retrieval_ms = round(float(lat_agg[0] or 0.0), 1)
    avg_llm_ms = round(float(lat_agg[1] or 0.0), 1)
    avg_total_latency_ms = round(float(lat_agg[2] or 0.0), 1)

    # Feedback counts
    fb_agg = db.execute(
        select(
            func.coalesce(func.sum(case((UserFeedback.rating == 1, 1), else_=0)), 0),
            func.coalesce(func.sum(case((UserFeedback.rating == -1, 1), else_=0)), 0),
        ).where(UserFeedback.user_id == current_user.id)
    ).one()
    positive_feedback = int(fb_agg[0] or 0)
    negative_feedback = int(fb_agg[1] or 0)
    total_fb = positive_feedback + negative_feedback
    satisfaction_rate_pct = round((positive_feedback / total_fb) * 100.0, 1) if total_fb > 0 else 0.0

    # Last 25 joined rows from latency_logs LEFT JOIN query_logs LEFT JOIN user_feedback
    # (so both successful queries and failed LLM calls appear in the observability log)
    rows = db.execute(
        select(LatencyLog, QueryLog, UserFeedback)
        .outerjoin(QueryLog, LatencyLog.query_log_id == QueryLog.id)
        .outerjoin(
            UserFeedback,
            and_(
                UserFeedback.query_log_id == QueryLog.id,
                UserFeedback.user_id == current_user.id,
            ),
        )
        .where(LatencyLog.user_id == current_user.id)
        .order_by(LatencyLog.created_at.desc(), LatencyLog.id.desc())
        .limit(25)
    ).all()

    recent_logs: list[RecentLogItem] = []
    for lat, ql, fb in rows:
        if ql is not None:
            preview = ql.user_query.replace("\n", " ").strip()
            if len(preview) > 120:
                preview = preview[:117].rstrip() + "..."
            mode = ql.mode
        else:
            preview = lat.error_message or "Failed request"
            if len(preview) > 120:
                preview = preview[:117].rstrip() + "..."
            mode = "error"

        recent_logs.append(
            RecentLogItem(
                query_log_id=lat.query_log_id,
                created_at=lat.created_at,
                mode=mode,
                query_preview=preview,
                retrieval_ms=round(float(lat.retrieval_ms), 1),
                llm_ms=round(float(lat.llm_ms), 1),
                total_latency_ms=round(float(lat.total_latency_ms), 1),
                prompt_tokens=lat.prompt_tokens,
                response_tokens=lat.response_tokens,
                status_code=lat.status_code,
                error_message=lat.error_message,
                rating=fb.rating if fb else None,
                comment=fb.comment if fb else None,
            )
        )

    return AnalyticsResponse(
        total_queries=total_queries,
        rag_queries=rag_queries,
        general_queries=general_queries,
        avg_retrieval_ms=avg_retrieval_ms,
        avg_llm_ms=avg_llm_ms,
        avg_total_latency_ms=avg_total_latency_ms,
        positive_feedback=positive_feedback,
        negative_feedback=negative_feedback,
        satisfaction_rate_pct=satisfaction_rate_pct,
        recent_logs=recent_logs,
    )

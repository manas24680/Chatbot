"""FastAPI application entrypoint: CORS, lifespan DB init, health route, and routers."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import STORAGE_DIR, settings
from app.database import check_db_connection, init_db
from app.routers import (
    analytics_routes,
    auth_routes,
    chat_routes,
    document_routes,
    feedback_routes,
)
from app.schemas import HealthResponse


@asynccontextmanager
async def lifespan(_app: FastAPI):
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    init_db()
    yield


app = FastAPI(
    title="Chatbot",
    version="1.0.0",
    description="5-layer local RAG chatbot powered by FastAPI, SQLAlchemy 2.x, NumPy, and Ollama.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse, tags=["health"])
def health_check() -> HealthResponse:
    db_ok = check_db_connection()
    return HealthResponse(
        status="ok" if db_ok else "degraded",
        db_connected=db_ok,
        model=settings.OLLAMA_MODEL,
    )


app.include_router(auth_routes.router)
app.include_router(document_routes.router)
app.include_router(chat_routes.router)
app.include_router(feedback_routes.router)
app.include_router(analytics_routes.router)

"""SQLAlchemy 2.x database engine, session factory, and declarative Base."""

from __future__ import annotations

from collections.abc import Generator

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import BASE_DIR, settings


class Base(DeclarativeBase):
    """Shared SQLAlchemy 2.x declarative base for all ORM models."""


def _resolve_db_url(raw_url: str) -> str:
    """Resolve relative SQLite paths (e.g. sqlite:///./chatbot.db) against backend/."""
    prefix = "sqlite:///./"
    if raw_url.startswith(prefix):
        rel_path = raw_url[len(prefix) :]
        abs_path = (BASE_DIR / rel_path).resolve()
        return f"sqlite:///{abs_path.as_posix()}"
    return raw_url


def _build_engine():
    db_url = _resolve_db_url(settings.DATABASE_URL)
    if db_url.startswith("sqlite"):
        eng = create_engine(
            db_url,
            connect_args={"check_same_thread": False},
            future=True,
        )

        @event.listens_for(eng, "connect")
        def _enable_sqlite_foreign_keys(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        return eng

    return create_engine(
        db_url,
        pool_pre_ping=True,
        pool_recycle=3600,
        future=True,
    )


engine = _build_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)


def _migrate_optional_user_columns() -> None:
    """Safely add profile columns, backfill split name, and drop removed ones."""
    inspector = inspect(engine)
    if "users" not in inspector.get_table_names():
        return
    existing = {col["name"] for col in inspector.get_columns("users")}
    additions = [
        ("first_name", "VARCHAR(80)"),
        ("last_name", "VARCHAR(80)"),
        ("dob", "VARCHAR(20)"),
        ("gender", "VARCHAR(30)"),
        ("phone", "VARCHAR(30)"),
        ("location", "VARCHAR(120)"),
        ("avatar_filename", "VARCHAR(255)"),
        ("avatar_updated_at", "VARCHAR(40)"),
    ]
    removals = ("job_title", "department", "bio")
    with engine.begin() as conn:
        for col_name, col_type in additions:
            if col_name not in existing:
                conn.execute(text(f"ALTER TABLE users ADD COLUMN {col_name} {col_type}"))

        # Backfill first_name / last_name from legacy full_name before dropping it
        if "full_name" in existing:
            rows = conn.execute(
                text("SELECT id, full_name FROM users WHERE full_name IS NOT NULL AND TRIM(full_name) <> ''")
            ).fetchall()
            for uid, fname in rows:
                parts = str(fname).strip().split(None, 1)
                first = parts[0][:80]
                last = parts[1][:80] if len(parts) > 1 else None
                conn.execute(
                    text(
                        "UPDATE users SET first_name = COALESCE(first_name, :first), "
                        "last_name = COALESCE(last_name, :last) WHERE id = :uid"
                    ),
                    {"first": first, "last": last, "uid": uid},
                )
            conn.execute(text("ALTER TABLE users DROP COLUMN full_name"))

        for col_name in removals:
            if col_name in existing:
                conn.execute(text(f"ALTER TABLE users DROP COLUMN {col_name}"))


def init_db() -> None:
    """Create all declared tables if they do not yet exist and apply additive migrations."""
    from app import models  # noqa: F401 - ensures model metadata is registered

    Base.metadata.create_all(bind=engine)
    _migrate_optional_user_columns()


def check_db_connection() -> bool:
    """Run a lightweight query to verify database connectivity."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

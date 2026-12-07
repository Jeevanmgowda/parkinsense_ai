from __future__ import annotations

import os
from pathlib import Path
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker

from ..core.paths import db_path as default_db_path, project_root
from .models import Base


def resolve_database_url(db_file: Path | str | None = None) -> str:
    env_url = os.environ.get("DATABASE_URL", "").strip()
    if env_url and db_file is None:
        if env_url.startswith("postgres://"):
            env_url = "postgresql+psycopg://" + env_url[len("postgres://"):]
        elif env_url.startswith("postgresql://") and "+psycopg" not in env_url:
            env_url = "postgresql+psycopg://" + env_url[len("postgresql://"):]
        return env_url
    target = Path(db_file) if db_file else default_db_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{target.as_posix()}"


def db_schema() -> str:
    return os.environ.get("PARKSENSE_DB_SCHEMA", "parksense").strip() or "parksense"


def make_engine(db_path: Path | str | None = None) -> Engine:
    url = resolve_database_url(db_path)
    is_sqlite = url.startswith("sqlite")
    if is_sqlite:
        engine = create_engine(
            url,
            connect_args={"check_same_thread": False, "timeout": 10},
            future=True,
        )

        @event.listens_for(engine, "connect")
        def _pragma(dbapi_conn, _):
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA foreign_keys=ON")
            cur.execute("PRAGMA busy_timeout=10000")
            cur.close()

        return engine

    schema = db_schema()
    engine = create_engine(url, pool_pre_ping=True, pool_size=5, max_overflow=10, future=True)

    @event.listens_for(engine, "connect")
    def _set_search_path(dbapi_conn, _):
        cur = dbapi_conn.cursor()
        cur.execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
        cur.execute(f'SET search_path TO "{schema}", public')
        cur.close()

    return engine


def run_migrations(engine: Engine) -> None:
    try:
        from alembic import command
        from alembic.config import Config

        ini_path = project_root() / "alembic.ini"
        if not ini_path.exists():
            ini_path = Path(__file__).resolve().parents[3] / "alembic.ini"
        if ini_path.exists():
            cfg = Config(str(ini_path))
            cfg.set_main_option("script_location", str(Path(__file__).resolve().parent / "migrations"))
            cfg.set_main_option("sqlalchemy.url", str(engine.url.render_as_string(hide_password=False)))
            with engine.begin() as conn:
                cfg.attributes["connection"] = conn
                command.upgrade(cfg, "head")
            return
    except Exception:
        pass
    Base.metadata.create_all(engine)


def initialize(engine: Engine) -> None:
    run_migrations(engine)


def make_session_factory(engine: Engine):
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False, future=True)

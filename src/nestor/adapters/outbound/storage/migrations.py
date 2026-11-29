"""Programmatic Alembic migration runner for PostgreSQL schema setup."""

from pathlib import Path

from alembic import command
from alembic.config import Config

from nestor.core.config.database import to_asyncpg_url


def resolve_alembic_ini_path() -> Path:
    """Locate ``alembic.ini`` from the current working directory or repository root."""
    cwd_candidate = Path.cwd() / "alembic.ini"
    if cwd_candidate.is_file():
        return cwd_candidate
    repo_candidate = Path(__file__).resolve().parents[4] / "alembic.ini"
    if repo_candidate.is_file():
        return repo_candidate
    msg = "Could not locate alembic.ini for database migrations."
    raise FileNotFoundError(msg)


def run_migrations(database_url: str, *, revision: str = "head") -> None:
    """Run Alembic migrations up to ``revision`` against ``database_url``."""
    ini_path = resolve_alembic_ini_path()
    cfg = Config(str(ini_path))
    cfg.set_main_option("script_location", str(ini_path.parent / "migrations"))
    cfg.set_main_option("sqlalchemy.url", to_asyncpg_url(database_url))
    command.upgrade(cfg, revision)

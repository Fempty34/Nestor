"""Async SQLAlchemy engine and session factory management for PostgreSQL."""

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from nestor.core.config.database import DatabaseConfig


def create_async_db_engine(config: DatabaseConfig) -> AsyncEngine:
    """Create a configured async SQLAlchemy engine backed by ``asyncpg``."""
    return create_async_engine(
        config.asyncpg_url,
        pool_size=config.pool_size,
        max_overflow=config.max_overflow,
        pool_timeout=config.pool_timeout,
        pool_pre_ping=True,
        echo=config.echo,
    )


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Create an async session maker bound to ``engine``."""
    return async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )

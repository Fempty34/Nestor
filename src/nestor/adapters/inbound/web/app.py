"""FastAPI application factory for the optional web inbound adapter."""

import asyncio
import logging
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import APIRouter, FastAPI
from psycopg import AsyncConnection
from psycopg.rows import DictRow
from psycopg_pool import AsyncConnectionPool
from sqlalchemy.ext.asyncio import AsyncEngine

from nestor.adapters.inbound.web.broadcaster import EventBroadcaster
from nestor.adapters.inbound.web.env_service import EnvService
from nestor.adapters.inbound.web.logging import (
    RingBufferLogHandler,
    configure_logging,
    get_log_buffer_handler,
    set_nestor_log_level,
)
from nestor.adapters.inbound.web.middleware import register_middlewares
from nestor.adapters.inbound.web.routes import (
    admin_config_router,
    admin_env_router,
    admin_logs_router,
    admin_stats_router,
    config_router,
    courses_router,
    health_router,
    sessions_router,
    ws_router,
)
from nestor.adapters.inbound.web.runtime import build_orchestrator_for_settings
from nestor.adapters.inbound.web.settings import WebServerSettings, get_settings
from nestor.adapters.outbound.storage.analytics import (
    AnalyticsRepository,
    InMemoryAnalyticsRepository,
    PostgresAnalyticsRepository,
)
from nestor.adapters.outbound.storage.course_repository import (
    CourseRepository,
    InMemoryCourseRepository,
    PostgresCourseRepository,
)
from nestor.adapters.outbound.storage.database import (
    create_async_db_engine,
    create_session_factory,
)
from nestor.adapters.outbound.storage.migrations import run_migrations
from nestor.adapters.outbound.storage.runtime_config_store import (
    InMemoryRuntimeConfigStore,
    PostgresRuntimeConfigStore,
    RuntimeConfigStore,
)
from nestor.adapters.outbound.storage.session_store import PostgresSessionManager
from nestor.adapters.outbound.telemetry.langfuse import (
    initialize_langfuse,
    shutdown_langfuse,
)
from nestor.core.config.database import DatabaseConfig
from nestor.core.config.runtime import RuntimeConfig
from nestor.pipeline.conspect.graph import create_postgres_checkpointer, create_psycopg_pool
from nestor.pipeline.orchestrator import PipelineOrchestrator

logger = logging.getLogger(__name__)


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize PostgreSQL pools/schemas, emit lifecycle logs, and drain resources."""
    settings: WebServerSettings = app.state.settings
    logger.info(
        "Starting %s v%s (env=%s, mode=%s, log_format=%s, persistence=%s)",
        settings.app_name,
        settings.app_version,
        settings.environment.value,
        settings.pipeline_mode.value,
        settings.log_format.value,
        "postgresql" if settings.database_url else "in-memory",
    )

    pg_pool: AsyncConnectionPool[AsyncConnection[DictRow]] | None = getattr(
        app.state, "pg_checkpointer_pool", None
    )
    db_engine: AsyncEngine | None = getattr(app.state, "db_engine", None)
    course_repo: CourseRepository = app.state.course_repository

    if settings.database_url and settings.auto_run_migrations:
        await asyncio.to_thread(run_migrations, settings.database_url)
    if pg_pool is not None:
        await pg_pool.open()
        pg_checkpointer = create_postgres_checkpointer(pg_pool)
        await pg_checkpointer.setup()
        app.state.pg_checkpointer = pg_checkpointer
        app.state.orchestrator.attach_checkpointer(pg_checkpointer)
    if isinstance(course_repo, PostgresCourseRepository):
        await course_repo.seed_defaults()
    runtime_config_store: RuntimeConfigStore | None = getattr(
        app.state, "runtime_config_store", None
    )
    if runtime_config_store is not None:
        active_runtime_config = await runtime_config_store.get_config()
        set_nestor_log_level(active_runtime_config.log_level)

    initialize_langfuse()

    try:
        yield
    finally:
        shutdown_langfuse()
        if getattr(app.state, "owns_orchestrator", False):
            await app.state.orchestrator.shutdown()
        if pg_pool is not None:
            await pg_pool.close()
        if db_engine is not None:
            await db_engine.dispose()
        temp_upload_dir: tempfile.TemporaryDirectory[str] | None = getattr(
            app.state, "temp_upload_dir", None
        )
        if temp_upload_dir is not None:
            temp_upload_dir.cleanup()
        logger.info("Shutting down %s", settings.app_name)


def create_app(
    settings: WebServerSettings | None = None,
    *,
    orchestrator: PipelineOrchestrator | None = None,
    broadcaster: EventBroadcaster | None = None,
    course_repository: CourseRepository | None = None,
    runtime_config_store: RuntimeConfigStore | None = None,
    analytics_repository: AnalyticsRepository | None = None,
    log_buffer: RingBufferLogHandler | None = None,
    env_service: EnvService | None = None,
) -> FastAPI:
    """Create and configure a FastAPI application instance.

    Uses the factory pattern so importing this module has no side effects and
    tests can inject isolated ``WebServerSettings``, ``PipelineOrchestrator``,
    and ``EventBroadcaster`` instances cleanly.
    """
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings, log_buffer=log_buffer)
    resolved_log_buffer = log_buffer or get_log_buffer_handler()

    resolved_broadcaster = broadcaster or EventBroadcaster(
        max_queue_size=resolved_settings.ws_max_queue_size,
        history_limit=resolved_settings.ws_history_limit,
    )

    runtime_defaults = RuntimeConfig.from_env(
        pipeline_mode=resolved_settings.pipeline_mode.value,
        log_level=resolved_settings.log_level.value,
        hitl_pause_after_preprocessing=resolved_settings.hitl_pause_after_preprocessing,
        hitl_pause_before_compile_on_ambiguous_math=(
            resolved_settings.hitl_pause_before_compile_on_ambiguous_math
        ),
        hitl_pause_before_completion=resolved_settings.hitl_pause_before_completion,
    )
    resolved_runtime_config_store: RuntimeConfigStore = (
        runtime_config_store or InMemoryRuntimeConfigStore(defaults=runtime_defaults)
    )

    db_engine: AsyncEngine | None = None
    pg_checkpointer_pool: AsyncConnectionPool[AsyncConnection[DictRow]] | None = None
    pg_session_manager: PostgresSessionManager | None = None
    pg_analytics_repo: PostgresAnalyticsRepository | None = None
    resolved_course_repo: CourseRepository = course_repository or InMemoryCourseRepository()

    owns_orchestrator = orchestrator is None
    if owns_orchestrator and resolved_settings.database_url:
        db_config = DatabaseConfig(
            url=resolved_settings.database_url,
            pool_size=resolved_settings.db_pool_size,
            max_overflow=resolved_settings.db_max_overflow,
            pool_timeout=resolved_settings.db_pool_timeout,
            echo=resolved_settings.db_echo,
        )
        db_engine = create_async_db_engine(db_config)
        session_factory = create_session_factory(db_engine)
        pg_session_manager = PostgresSessionManager(session_factory)
        if analytics_repository is None:
            pg_analytics_repo = PostgresAnalyticsRepository(session_factory)
        if course_repository is None:
            resolved_course_repo = PostgresCourseRepository(session_factory)
        if runtime_config_store is None:
            resolved_runtime_config_store = PostgresRuntimeConfigStore(
                session_factory,
                defaults=runtime_defaults,
            )
        pg_checkpointer_pool = create_psycopg_pool(
            db_config.psycopg_url,
            min_size=1,
            max_size=max(2, resolved_settings.db_pool_size),
        )

    resolved_orchestrator = orchestrator or build_orchestrator_for_settings(
        resolved_settings,
        resolved_broadcaster,
        session_manager=pg_session_manager,
        runtime_config_store=resolved_runtime_config_store,
    )
    if orchestrator is not None:
        resolved_orchestrator.add_observer(resolved_broadcaster)

    resolved_analytics_repo: AnalyticsRepository = (
        analytics_repository
        or pg_analytics_repo
        or InMemoryAnalyticsRepository(resolved_orchestrator.session_manager, resolved_course_repo)
    )

    temp_upload_dir: tempfile.TemporaryDirectory[str] | None = None
    if resolved_settings.upload_dir is not None:
        upload_dir = Path(resolved_settings.upload_dir)
        upload_dir.mkdir(parents=True, exist_ok=True)
    else:
        temp_upload_dir = tempfile.TemporaryDirectory(prefix="nestor_web_uploads_")
        upload_dir = Path(temp_upload_dir.name)

    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        debug=resolved_settings.debug,
        lifespan=_lifespan,
    )
    app.state.settings = resolved_settings
    app.state.broadcaster = resolved_broadcaster
    app.state.log_buffer = resolved_log_buffer
    app.state.orchestrator = resolved_orchestrator
    app.state.owns_orchestrator = owns_orchestrator
    app.state.course_repository = resolved_course_repo
    app.state.analytics_repository = resolved_analytics_repo
    app.state.runtime_config_store = resolved_runtime_config_store
    app.state.env_service = env_service or EnvService()
    app.state.db_engine = db_engine
    app.state.pg_checkpointer = None
    app.state.pg_checkpointer_pool = pg_checkpointer_pool
    app.state.upload_dir = upload_dir
    app.state.temp_upload_dir = temp_upload_dir

    register_middlewares(app, resolved_settings)
    app.include_router(health_router)
    app.include_router(config_router)
    app.include_router(courses_router)
    app.include_router(sessions_router)
    app.include_router(ws_router)

    api_v1_router = APIRouter(prefix="/api/v1")
    api_v1_router.include_router(admin_config_router)
    api_v1_router.include_router(admin_env_router)
    api_v1_router.include_router(admin_logs_router)
    api_v1_router.include_router(admin_stats_router)
    api_v1_router.include_router(config_router)
    api_v1_router.include_router(courses_router)
    api_v1_router.include_router(sessions_router)
    app.include_router(api_v1_router)

    return app

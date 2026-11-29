"""FastAPI application factory for the optional web inbound adapter."""

import logging
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import APIRouter, FastAPI

from nestor.adapters.inbound.web.broadcaster import EventBroadcaster
from nestor.adapters.inbound.web.logging import configure_logging
from nestor.adapters.inbound.web.middleware import register_middlewares
from nestor.adapters.inbound.web.routes import (
    courses_router,
    health_router,
    sessions_router,
    ws_router,
)
from nestor.adapters.inbound.web.runtime import build_orchestrator_for_settings
from nestor.adapters.inbound.web.settings import WebServerSettings, get_settings
from nestor.pipeline.orchestrator import PipelineOrchestrator

logger = logging.getLogger(__name__)


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Emit structured startup/shutdown logs and drain owned orchestration tasks."""
    settings: WebServerSettings = app.state.settings
    logger.info(
        "Starting %s v%s (env=%s, mode=%s, log_format=%s)",
        settings.app_name,
        settings.app_version,
        settings.environment.value,
        settings.pipeline_mode.value,
        settings.log_format.value,
    )
    try:
        yield
    finally:
        if getattr(app.state, "owns_orchestrator", False):
            await app.state.orchestrator.shutdown()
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
) -> FastAPI:
    """Create and configure a FastAPI application instance.

    Uses the factory pattern so importing this module has no side effects and
    tests can inject isolated ``WebServerSettings``, ``PipelineOrchestrator``,
    and ``EventBroadcaster`` instances cleanly.
    """
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings)

    resolved_broadcaster = broadcaster or EventBroadcaster(
        max_queue_size=resolved_settings.ws_max_queue_size,
        history_limit=resolved_settings.ws_history_limit,
    )
    owns_orchestrator = orchestrator is None
    resolved_orchestrator = orchestrator or build_orchestrator_for_settings(
        resolved_settings,
        resolved_broadcaster,
    )
    if orchestrator is not None:
        resolved_orchestrator.add_observer(resolved_broadcaster)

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
    app.state.orchestrator = resolved_orchestrator
    app.state.owns_orchestrator = owns_orchestrator
    app.state.upload_dir = upload_dir
    app.state.temp_upload_dir = temp_upload_dir

    register_middlewares(app, resolved_settings)
    app.include_router(health_router)
    app.include_router(courses_router)
    app.include_router(sessions_router)
    app.include_router(ws_router)

    api_v1_router = APIRouter(prefix="/api/v1")
    api_v1_router.include_router(courses_router)
    api_v1_router.include_router(sessions_router)
    app.include_router(api_v1_router)

    return app

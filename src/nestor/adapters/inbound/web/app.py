"""FastAPI application factory for the optional web inbound adapter."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from nestor.adapters.inbound.web.logging import configure_logging
from nestor.adapters.inbound.web.middleware import register_middlewares
from nestor.adapters.inbound.web.routes import health_router
from nestor.adapters.inbound.web.settings import WebServerSettings, get_settings

logger = logging.getLogger(__name__)


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Emit structured startup and shutdown logs for the web adapter."""
    settings: WebServerSettings = app.state.settings
    logger.info(
        "Starting %s v%s (env=%s, log_format=%s)",
        settings.app_name,
        settings.app_version,
        settings.environment.value,
        settings.log_format.value,
    )
    try:
        yield
    finally:
        logger.info("Shutting down %s", settings.app_name)


def create_app(settings: WebServerSettings | None = None) -> FastAPI:
    """Create and configure a FastAPI application instance.

    Uses the factory pattern so importing this module has no side effects and
    tests can inject isolated ``WebServerSettings`` instances cleanly.
    """
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings)

    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        debug=resolved_settings.debug,
        lifespan=_lifespan,
    )
    app.state.settings = resolved_settings

    register_middlewares(app, resolved_settings)
    app.include_router(health_router)

    return app

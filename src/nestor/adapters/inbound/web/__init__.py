"""Optional Web inbound adapter: FastAPI HTTP transport for the Nestor pipeline."""

from nestor.adapters.inbound.web.app import create_app
from nestor.adapters.inbound.web.logging import configure_logging, request_id_ctx
from nestor.adapters.inbound.web.middleware import RequestIdMiddleware
from nestor.adapters.inbound.web.schemas import HealthResponse, HealthStatus
from nestor.adapters.inbound.web.settings import (
    Environment,
    LogFormat,
    LogLevel,
    WebServerSettings,
    get_settings,
)

__all__ = [
    "Environment",
    "HealthResponse",
    "HealthStatus",
    "LogFormat",
    "LogLevel",
    "RequestIdMiddleware",
    "WebServerSettings",
    "configure_logging",
    "create_app",
    "get_settings",
    "request_id_ctx",
]

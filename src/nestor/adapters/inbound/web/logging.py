"""Structured logging configuration with request correlation context."""

import json
import logging
import sys
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

from nestor.adapters.inbound.web.settings import LogFormat, LogLevel, WebServerSettings
from nestor.core.config.runtime import RuntimeConfig

_NESTOR_HANDLER_TAG = "_nestor_web_handler"

request_id_ctx: ContextVar[str] = ContextVar("nestor_request_id", default="-")


class RequestIdFilter(logging.Filter):
    """Inject the active request correlation ID into each log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Populate ``record.request_id`` from the current async context."""
        record.request_id = request_id_ctx.get()
        return True


class TextLogFormatter(logging.Formatter):
    """Human-readable formatter including timestamp, level, request ID, and logger."""

    def __init__(self) -> None:
        super().__init__(
            fmt="%(asctime)s | %(levelname)-8s | [%(request_id)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S%z",
        )


class JsonLogFormatter(logging.Formatter):
    """Single-line JSON formatter suitable for container log aggregation."""

    def format(self, record: logging.LogRecord) -> str:
        """Serialize log record metadata and message into a JSON string."""
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", "-"),
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def set_nestor_log_level(level: str | LogLevel) -> str:
    """Dynamically update the ``nestor`` logger and web handler level without recreating handlers."""
    resolved = level.value if isinstance(level, LogLevel) else str(level).strip().upper()
    logger = logging.getLogger("nestor")
    logger.setLevel(resolved)
    for handler in logger.handlers:
        if getattr(handler, _NESTOR_HANDLER_TAG, False):
            handler.setLevel(resolved)
    return resolved


def configure_logging(
    settings: WebServerSettings,
    *,
    runtime_config: RuntimeConfig | None = None,
) -> logging.Logger:
    """Configure the ``nestor`` logger idempotently from web adapter settings.

    Replaces any previously attached handler created by this adapter so
    repeated calls to ``create_app()`` (e.g. across tests) do not duplicate logs.
    """
    active_level = (
        runtime_config.log_level if runtime_config is not None else settings.log_level.value
    )
    logger = logging.getLogger("nestor")
    logger.setLevel(active_level)

    for existing in list(logger.handlers):
        if getattr(existing, _NESTOR_HANDLER_TAG, False):
            logger.removeHandler(existing)
            existing.close()

    handler = logging.StreamHandler(sys.stdout)
    setattr(handler, _NESTOR_HANDLER_TAG, True)
    handler.setLevel(active_level)
    handler.addFilter(RequestIdFilter())

    formatter: logging.Formatter = (
        JsonLogFormatter() if settings.log_format is LogFormat.JSON else TextLogFormatter()
    )
    handler.setFormatter(formatter)

    logger.addHandler(handler)
    return logger

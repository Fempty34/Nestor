"""Structured logging configuration, request correlation, and in-memory ring buffer."""

import asyncio
import contextlib
import json
import logging
import sys
import threading
from collections import deque
from collections.abc import AsyncIterator
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict

from nestor.adapters.inbound.web.settings import LogFormat, LogLevel, WebServerSettings
from nestor.core.config.runtime import RuntimeConfig

_NESTOR_HANDLER_TAG = "_nestor_web_handler"
_NESTOR_BUFFER_HANDLER_TAG = "_nestor_log_buffer_handler"

request_id_ctx: ContextVar[str] = ContextVar("nestor_request_id", default="-")


class LogEntry(BaseModel):
    """Structured application or pipeline log record stored in the admin ring buffer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    timestamp: datetime
    level: str
    logger: str
    request_id: str = "-"
    message: str
    exception: str | None = None

    def matches(
        self,
        *,
        level: str | None = None,
        logger: str | None = None,
        request_id: str | None = None,
        search: str | None = None,
    ) -> bool:
        """Return True if this log entry satisfies all non-None filter criteria."""
        if level is not None and self.level.upper() != level.strip().upper():
            return False
        if logger is not None and logger.strip().lower() not in self.logger.lower():
            return False
        if request_id is not None and self.request_id != request_id.strip():
            return False
        if search is not None:
            needle = search.strip().lower()
            haystack = self.message.lower()
            exc_haystack = self.exception.lower() if self.exception else ""
            if needle not in haystack and needle not in exc_haystack:
                return False
        return True


def _enqueue_log_drop_oldest(queue: asyncio.Queue[LogEntry], entry: LogEntry) -> None:
    """Insert a log entry into a bounded subscriber queue, evicting the oldest if full."""
    try:
        queue.put_nowait(entry)
    except asyncio.QueueFull:
        with contextlib.suppress(asyncio.QueueEmpty):
            queue.get_nowait()
        with contextlib.suppress(asyncio.QueueFull):
            queue.put_nowait(entry)


class RingBufferLogHandler(logging.Handler):
    """Thread-safe in-memory ring-buffer ``logging.Handler`` with live async subscribers."""

    def __init__(
        self,
        *,
        capacity: int = 1000,
        max_subscriber_queue_size: int = 256,
    ) -> None:
        if capacity < 1:
            msg = f"capacity must be >= 1, got {capacity}."
            raise ValueError(msg)
        if max_subscriber_queue_size < 1:
            msg = f"max_subscriber_queue_size must be >= 1, got {max_subscriber_queue_size}."
            raise ValueError(msg)

        super().__init__()
        self._capacity = capacity
        self._max_subscriber_queue_size = max_subscriber_queue_size
        self._buffer: deque[LogEntry] = deque(maxlen=capacity)
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[LogEntry]]] = set()
        self._buffer_lock = threading.RLock()
        self._exc_formatter = logging.Formatter()

    @property
    def capacity(self) -> int:
        """Maximum number of structured log entries retained in the ring buffer."""
        return self._capacity

    def __len__(self) -> int:
        with self._buffer_lock:
            return len(self._buffer)

    def subscriber_count(self) -> int:
        """Return the number of active live log-tailing subscribers."""
        with self._buffer_lock:
            return len(self._subscribers)

    def clear(self) -> None:
        """Remove all buffered log entries."""
        with self._buffer_lock:
            self._buffer.clear()

    def emit(self, record: logging.LogRecord) -> None:
        """Capture a ``LogRecord`` into the ring buffer and notify live subscribers."""
        try:
            exception_text = (
                self._exc_formatter.formatException(record.exc_info) if record.exc_info else None
            )
            entry = LogEntry(
                timestamp=datetime.fromtimestamp(record.created, tz=UTC),
                level=record.levelname,
                logger=record.name,
                request_id=getattr(record, "request_id", "-"),
                message=record.getMessage(),
                exception=exception_text,
            )
            with self._buffer_lock:
                self._buffer.append(entry)
                subscribers = tuple(self._subscribers)

            for loop, queue in subscribers:
                if not loop.is_closed():
                    with contextlib.suppress(RuntimeError):
                        loop.call_soon_threadsafe(_enqueue_log_drop_oldest, queue, entry)
        except Exception:
            self.handleError(record)

    def query(
        self,
        *,
        level: str | None = None,
        logger: str | None = None,
        request_id: str | None = None,
        search: str | None = None,
        limit: int = 50,
        offset: int = 0,
        descending: bool = True,
    ) -> tuple[list[LogEntry], int]:
        """Filter and paginate buffered log entries, returning ``(items, total_matching)``."""
        with self._buffer_lock:
            snapshot = list(self._buffer)

        matched = [
            entry
            for entry in snapshot
            if entry.matches(
                level=level,
                logger=logger,
                request_id=request_id,
                search=search,
            )
        ]
        total = len(matched)
        if descending:
            matched.reverse()
        return matched[offset : offset + limit], total

    @contextlib.asynccontextmanager
    async def subscribe(
        self,
        *,
        tail: int = 0,
        level: str | None = None,
        logger: str | None = None,
        request_id: str | None = None,
        search: str | None = None,
    ) -> AsyncIterator[tuple[list[LogEntry], asyncio.Queue[LogEntry]]]:
        """Atomically snapshot trailing matching logs and register a live async queue."""
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[LogEntry] = asyncio.Queue(maxsize=self._max_subscriber_queue_size)
        subscription = (loop, queue)

        with self._buffer_lock:
            if tail > 0:
                matched = [
                    entry
                    for entry in self._buffer
                    if entry.matches(
                        level=level,
                        logger=logger,
                        request_id=request_id,
                        search=search,
                    )
                ]
                initial = matched[-tail:]
            else:
                initial = []
            self._subscribers.add(subscription)

        try:
            yield initial, queue
        finally:
            with self._buffer_lock:
                self._subscribers.discard(subscription)

    def close(self) -> None:
        """Clear subscriber references and release handler resources."""
        with self._buffer_lock:
            self._subscribers.clear()
        super().close()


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
        if getattr(handler, _NESTOR_HANDLER_TAG, False) or getattr(
            handler, _NESTOR_BUFFER_HANDLER_TAG, False
        ):
            handler.setLevel(resolved)
    return resolved


def get_log_buffer_handler(logger_name: str = "nestor") -> RingBufferLogHandler | None:
    """Return the active ``RingBufferLogHandler`` attached to ``logger_name``, if any."""
    logger = logging.getLogger(logger_name)
    for handler in logger.handlers:
        if isinstance(handler, RingBufferLogHandler) and getattr(
            handler, _NESTOR_BUFFER_HANDLER_TAG, False
        ):
            return handler
    return None


def configure_logging(
    settings: WebServerSettings,
    *,
    runtime_config: RuntimeConfig | None = None,
    log_buffer: RingBufferLogHandler | None = None,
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
        if getattr(existing, _NESTOR_HANDLER_TAG, False) or getattr(
            existing, _NESTOR_BUFFER_HANDLER_TAG, False
        ):
            logger.removeHandler(existing)
            existing.close()

    request_filter = RequestIdFilter()

    handler = logging.StreamHandler(sys.stdout)
    setattr(handler, _NESTOR_HANDLER_TAG, True)
    handler.setLevel(active_level)
    handler.addFilter(request_filter)

    formatter: logging.Formatter = (
        JsonLogFormatter() if settings.log_format is LogFormat.JSON else TextLogFormatter()
    )
    handler.setFormatter(formatter)

    buffer_handler = log_buffer or RingBufferLogHandler(
        capacity=settings.log_buffer_capacity,
        max_subscriber_queue_size=settings.ws_max_queue_size,
    )
    setattr(buffer_handler, _NESTOR_BUFFER_HANDLER_TAG, True)
    buffer_handler.setLevel(active_level)
    buffer_handler.addFilter(request_filter)

    logger.addHandler(handler)
    logger.addHandler(buffer_handler)
    return logger

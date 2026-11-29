"""Baseline HTTP middlewares (Request ID correlation and CORS) for the web adapter."""

import logging
import re
import time
import uuid

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from nestor.adapters.inbound.web.logging import request_id_ctx, set_nestor_log_level
from nestor.adapters.inbound.web.settings import WebServerSettings
from nestor.core.config.runtime import RuntimeConfigProvider

logger = logging.getLogger(__name__)

_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


def _sanitize_request_id(raw_value: str | None) -> str:
    """Validate an incoming request ID or generate a fresh UUID4.

    Restricting accepted characters blocks header/log injection and bounds size.
    """
    if raw_value is not None:
        candidate = raw_value.strip()
        if _REQUEST_ID_PATTERN.fullmatch(candidate):
            return candidate
    return str(uuid.uuid4())


class RequestIdMiddleware:
    """Pure ASGI middleware propagating ``X-Request-ID`` across context and responses."""

    def __init__(self, app: ASGIApp, *, header_name: str = "X-Request-ID") -> None:
        self.app = app
        self.header_name = header_name
        self._header_name_bytes = header_name.lower().encode("latin-1")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Bind a correlation ID to the request lifecycle and response headers."""
        scope_type = scope.get("type")
        if scope_type not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return

        incoming_id: str | None = None
        for name, value in scope.get("headers", ()):
            if name.lower() == self._header_name_bytes:
                incoming_id = value.decode("latin-1", errors="ignore")
                break

        request_id = _sanitize_request_id(incoming_id)
        scope.setdefault("state", {})["request_id"] = request_id
        token = request_id_ctx.set(request_id)

        app = scope.get("app")
        store = getattr(getattr(app, "state", None), "runtime_config_store", None)
        if isinstance(store, RuntimeConfigProvider):
            try:
                active_cfg = await store.get_config()
                set_nestor_log_level(active_cfg.log_level)
            except Exception:
                logger.debug("Failed to refresh runtime log level for request", exc_info=True)

        start = time.perf_counter()
        status_code: int | None = None

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                headers = MutableHeaders(scope=message)
                headers[self.header_name] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            if scope_type == "http":
                duration_ms = (time.perf_counter() - start) * 1000.0
                logger.info(
                    "HTTP %s %s -> %s (%.2f ms)",
                    scope.get("method", "-"),
                    scope.get("path", "-"),
                    status_code if status_code is not None else "error",
                    duration_ms,
                )
            request_id_ctx.reset(token)


def register_middlewares(app: FastAPI, settings: WebServerSettings) -> None:
    """Attach baseline CORS and Request ID middlewares to the FastAPI application.

    Registration order matters because Starlette applies middlewares LIFO:
    ``CORSMiddleware`` is added first and ``RequestIdMiddleware`` second so that
    every response—including CORS preflights and rejections—carries a Request ID.
    """
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_allow_origins,
        allow_credentials=settings.cors_allow_credentials,
        allow_methods=settings.cors_allow_methods,
        allow_headers=settings.cors_allow_headers,
        expose_headers=settings.cors_expose_headers,
    )
    app.add_middleware(
        RequestIdMiddleware,
        header_name=settings.request_id_header,
    )

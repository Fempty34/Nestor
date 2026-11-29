"""Unit and endpoint tests for ring-buffer logging and /api/v1/admin/logs routes."""

import logging
from typing import Any

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from nestor.adapters.inbound.web.app import create_app
from nestor.adapters.inbound.web.logging import (
    _NESTOR_BUFFER_HANDLER_TAG,
    RequestIdFilter,
    RingBufferLogHandler,
    configure_logging,
    set_nestor_log_level,
)
from nestor.adapters.inbound.web.settings import Environment, LogLevel, WebServerSettings


def _make_record(
    name: str,
    level: int,
    message: str,
    *,
    request_id: str = "-",
    exc_info: Any = None,
) -> logging.LogRecord:
    record = logging.LogRecord(
        name=name,
        level=level,
        pathname=__file__,
        lineno=1,
        msg=message,
        args=(),
        exc_info=exc_info,
    )
    record.request_id = request_id
    return record


def _make_client(*, log_buffer: RingBufferLogHandler | None = None) -> TestClient:
    settings = WebServerSettings(
        _env_file=None,  # type: ignore[call-arg]
        environment=Environment.TEST,
        log_level=LogLevel.DEBUG,
        log_buffer_capacity=100,
    )
    app = create_app(settings=settings, log_buffer=log_buffer)
    return TestClient(app)


class TestRingBufferLogHandler:
    """Verifies ring-buffer eviction, filtering, pagination, and configuration."""

    def test_invalid_capacity_raises_value_error(self) -> None:
        """Reject non-positive buffer capacity or subscriber queue size."""
        with pytest.raises(ValueError, match="capacity"):
            RingBufferLogHandler(capacity=0)
        with pytest.raises(ValueError, match="max_subscriber_queue_size"):
            RingBufferLogHandler(capacity=10, max_subscriber_queue_size=0)

    def test_evicts_oldest_records_when_capacity_exceeded(self) -> None:
        """Retain only the newest N records when more than capacity are emitted."""
        handler = RingBufferLogHandler(capacity=3)
        for idx in range(5):
            handler.emit(_make_record("nestor.pipeline", logging.INFO, f"msg-{idx}"))

        assert len(handler) == 3
        items, total = handler.query(descending=False)
        assert total == 3
        assert [entry.message for entry in items] == ["msg-2", "msg-3", "msg-4"]

        handler.clear()
        assert len(handler) == 0

    def test_query_filters_by_level_logger_request_id_and_search(self) -> None:
        """Verify all query filters and pagination work independently and combined."""
        handler = RingBufferLogHandler(capacity=20)
        handler.emit(
            _make_record(
                "nestor.pipeline.drafting",
                logging.INFO,
                "Draft generated",
                request_id="req-1",
            )
        )
        handler.emit(
            _make_record(
                "nestor.pipeline.critic",
                logging.WARNING,
                "Ambiguous integral found",
                request_id="req-1",
            )
        )
        handler.emit(
            _make_record(
                "nestor.adapters.compiler",
                logging.ERROR,
                "Undefined control sequence",
                request_id="req-2",
            )
        )
        handler.emit(
            _make_record(
                "nestor.pipeline.patcher",
                logging.ERROR,
                "Patch failed for theorem",
                request_id="req-3",
            )
        )

        # Level filter (case-insensitive)
        errors, err_total = handler.query(level="error", descending=False)
        assert err_total == 2
        assert [e.request_id for e in errors] == ["req-2", "req-3"]

        # Logger substring filter
        pipeline_logs, pipe_total = handler.query(logger="PIPELINE", descending=False)
        assert pipe_total == 3
        assert len(pipeline_logs) == 3

        # Request ID exact filter
        req1_logs, req1_total = handler.query(request_id="req-1", descending=False)
        assert req1_total == 2
        assert len(req1_logs) == 2

        # Text search filter
        search_logs, search_total = handler.query(search="integral")
        assert search_total == 1
        assert search_logs[0].logger == "nestor.pipeline.critic"

        # Combined filters + pagination (newest first)
        page1, total = handler.query(level="ERROR", limit=1, offset=0, descending=True)
        page2, _ = handler.query(level="ERROR", limit=1, offset=1, descending=True)
        assert total == 2
        assert page1[0].request_id == "req-3"
        assert page2[0].request_id == "req-2"

    def test_configure_logging_attaches_idempotent_buffer_and_updates_level(self) -> None:
        """Repeated configure_logging replaces buffer handler without duplicating it."""
        settings = WebServerSettings(
            _env_file=None,  # type: ignore[call-arg]
            environment=Environment.TEST,
            log_level=LogLevel.INFO,
        )
        nestor_logger = logging.getLogger("nestor")

        configure_logging(settings)
        configure_logging(settings)

        buffer_handlers = [
            h for h in nestor_logger.handlers if getattr(h, _NESTOR_BUFFER_HANDLER_TAG, False)
        ]
        assert len(buffer_handlers) == 1
        assert isinstance(buffer_handlers[0], RingBufferLogHandler)

        set_nestor_log_level(LogLevel.WARNING)
        assert buffer_handlers[0].level == logging.WARNING


class TestAdminLogsEndpoints:
    """Verifies GET /api/v1/admin/logs and WS /api/v1/admin/logs/ws."""

    def test_get_admin_logs_returns_filtered_and_paginated_entries(self) -> None:
        """GET /api/v1/admin/logs supports level, logger, request_id, search, and pagination."""
        buffer = RingBufferLogHandler(capacity=50)
        buffer.emit(
            _make_record(
                "nestor.pipeline.orchestrator",
                logging.INFO,
                "Pipeline started",
                request_id="req-alpha",
            )
        )
        buffer.emit(
            _make_record(
                "nestor.pipeline.critic",
                logging.ERROR,
                "Proof gap detected",
                request_id="req-alpha",
            )
        )
        buffer.emit(
            _make_record(
                "nestor.adapters.web",
                logging.WARNING,
                "Slow request warning",
                request_id="req-beta",
            )
        )

        with _make_client(log_buffer=buffer) as client:
            resp = client.get(
                "/api/v1/admin/logs",
                params={"level": "error", "request_id": "req-alpha"},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["total"] == 1
            assert body["has_more"] is False
            assert body["buffer_capacity"] == 50
            assert body["items"][0]["message"] == "Proof gap detected"
            assert body["items"][0]["level"] == "ERROR"
            assert body["items"][0]["logger"] == "nestor.pipeline.critic"

            # Pagination check
            paged = client.get(
                "/api/v1/admin/logs",
                params={"limit": 1, "offset": 0, "order": "asc"},
            )
            assert paged.status_code == 200
            paged_body = paged.json()
            assert paged_body["limit"] == 1
            assert paged_body["offset"] == 0
            assert paged_body["has_more"] is True
            assert paged_body["items"][0]["message"] == "Pipeline started"

    def test_get_admin_logs_captures_http_request_correlation(self) -> None:
        """HTTP requests emit correlated logs queryable via request_id."""
        with _make_client() as client:
            health_resp = client.get("/health", headers={"X-Request-ID": "trace-xyz-42"})
            assert health_resp.status_code == 200

            logs_resp = client.get("/api/v1/admin/logs", params={"request_id": "trace-xyz-42"})
            assert logs_resp.status_code == 200
            items = logs_resp.json()["items"]
            assert any("HTTP GET /health -> 200" in item["message"] for item in items)
            assert all(item["request_id"] == "trace-xyz-42" for item in items)

    def test_get_admin_logs_rejects_invalid_level_with_422(self) -> None:
        """Invalid log level query parameter returns HTTP 422."""
        with _make_client() as client:
            resp = client.get("/api/v1/admin/logs", params={"level": "VERBOSE"})
        assert resp.status_code == 422

    def test_ws_admin_logs_streams_tail_live_logs_and_pong(self) -> None:
        """WS /api/v1/admin/logs/ws replays tail logs, filters live logs, and handles ping."""
        buffer = RingBufferLogHandler(capacity=50)
        buffer.addFilter(RequestIdFilter())
        buffer.emit(_make_record("nestor.pipeline", logging.INFO, "old-info", request_id="r0"))
        buffer.emit(_make_record("nestor.pipeline", logging.ERROR, "old-error", request_id="r0"))

        with (
            _make_client(log_buffer=buffer) as client,
            client.websocket_connect("/api/v1/admin/logs/ws?level=ERROR&tail=10") as ws,
        ):
            # Only the matching ERROR tail record should arrive initially
            first = ws.receive_json()
            assert first["type"] == "log"
            assert first["level"] == "ERROR"
            assert first["message"] == "old-error"

            # Emit a non-matching INFO and a matching ERROR while connected
            buffer.emit(
                _make_record("nestor.pipeline", logging.INFO, "live-ignored", request_id="r1")
            )
            buffer.emit(
                _make_record("nestor.pipeline", logging.ERROR, "live-error", request_id="r2")
            )

            live = ws.receive_json()
            assert live["type"] == "log"
            assert live["message"] == "live-error"
            assert live["request_id"] == "r2"

            # Ping / pong keepalive
            ws.send_text("ping")
            pong = ws.receive_json()
            assert pong["type"] == "pong"

    def test_ws_admin_logs_rejects_invalid_level_with_4422(self) -> None:
        """Invalid level filter on WS emits error event and closes with 4422."""
        with (
            _make_client() as client,
            client.websocket_connect("/api/v1/admin/logs/ws?level=NOTALEVEL") as ws,
        ):
            err = ws.receive_json()
            assert err["type"] == "error"
            assert err["code"] == "invalid_filter"
            with pytest.raises(WebSocketDisconnect) as exc_info:
                ws.receive_json()
            assert exc_info.value.code == 4422

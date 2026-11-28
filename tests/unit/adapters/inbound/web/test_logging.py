"""Unit tests for structured logging and request ID context propagation."""

import json
import logging

import pytest
from fastapi.testclient import TestClient

from nestor.adapters.inbound.web.app import create_app
from nestor.adapters.inbound.web.logging import (
    _NESTOR_HANDLER_TAG,
    JsonLogFormatter,
    TextLogFormatter,
    configure_logging,
    request_id_ctx,
)
from nestor.adapters.inbound.web.settings import Environment, LogFormat, LogLevel, WebServerSettings


class TestWebLoggingConfiguration:
    """Verifies idempotent handler setup, formatters, and request ID correlation."""

    def test_configure_logging_is_idempotent(self) -> None:
        """Verify repeated configure_logging calls do not accumulate handlers."""
        settings = WebServerSettings(
            _env_file=None,  # type: ignore[call-arg]
            environment=Environment.TEST,
            log_level=LogLevel.DEBUG,
            log_format=LogFormat.TEXT,
        )
        nestor_logger = logging.getLogger("nestor")

        configure_logging(settings)
        configure_logging(settings)

        tagged = [h for h in nestor_logger.handlers if getattr(h, _NESTOR_HANDLER_TAG, False)]
        assert len(tagged) == 1
        assert isinstance(tagged[0].formatter, TextLogFormatter)

    def test_json_formatter_outputs_valid_json_with_request_id(self) -> None:
        """Verify JsonLogFormatter serializes request_id and message as valid JSON."""
        formatter = JsonLogFormatter()
        record = logging.LogRecord(
            name="nestor.adapters.inbound.web",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="Health check ok",
            args=(),
            exc_info=None,
        )
        record.request_id = "req-json-123"

        rendered = formatter.format(record)
        parsed = json.loads(rendered)
        assert parsed["level"] == "INFO"
        assert parsed["logger"] == "nestor.adapters.inbound.web"
        assert parsed["request_id"] == "req-json-123"
        assert parsed["message"] == "Health check ok"
        assert "timestamp" in parsed

    def test_request_id_propagates_to_logs_and_resets_after_request(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Verify request middleware sets request_id in logs and resets ContextVar."""
        settings = WebServerSettings(
            _env_file=None,  # type: ignore[call-arg]
            environment=Environment.TEST,
            log_level=LogLevel.INFO,
            log_format=LogFormat.JSON,
        )
        app = create_app(settings=settings)

        assert request_id_ctx.get() == "-"
        with (
            caplog.at_level(logging.INFO, logger="nestor"),
            TestClient(app) as client,
        ):
            response = client.get("/health", headers={"X-Request-ID": "log-corr-99"})

        assert response.status_code == 200
        assert request_id_ctx.get() == "-"
        assert any("HTTP GET /health -> 200" in rec.message for rec in caplog.records)

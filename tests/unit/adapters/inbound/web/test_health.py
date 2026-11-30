"""Unit tests for /health endpoint, baseline middlewares, and architectural isolation."""

import logging
import subprocess
import sys
import tomllib
import uuid
from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import nestor
from nestor.adapters.inbound.web import Environment, WebServerSettings, create_app


def _make_test_client(**overrides: object) -> TestClient:
    """Create a TestClient backed by an isolated test WebServerSettings."""
    settings = WebServerSettings(
        _env_file=None,  # type: ignore[call-arg]
        environment=Environment.TEST,
        cors_allow_origins=["https://ui.nestor.local"],
        **overrides,  # type: ignore[arg-type]
    )
    app = create_app(settings=settings)
    return TestClient(app)


class TestHealthEndpoint:
    """Verifies GET /health contract and baseline middleware behavior."""

    def test_health_returns_ok_and_generates_request_id(self) -> None:
        """Verify /health returns 200 OK, schema fields, and valid UUID request ID."""
        with _make_test_client() as client:
            response = client.get("/health")

        assert response.status_code == 200
        payload = response.json()
        assert payload["status"] == "ok"
        assert payload["service"] == "Nestor API"
        assert payload["version"] == nestor.__version__
        assert payload["environment"] == "test"
        assert payload["compiler_mode"] == "tectonic"

        parsed_ts = datetime.fromisoformat(payload["timestamp"])
        assert parsed_ts.tzinfo is not None

        header_request_id = response.headers["X-Request-ID"]
        assert payload["request_id"] == header_request_id
        assert uuid.UUID(header_request_id).version == 4

    def test_health_preserves_valid_client_request_id(self) -> None:
        """Verify valid client-supplied X-Request-ID is echoed in headers and body."""
        custom_id = "trace-lec_01.part-2"
        with _make_test_client() as client:
            response = client.get("/health", headers={"X-Request-ID": custom_id})

        assert response.status_code == 200
        assert response.headers["X-Request-ID"] == custom_id
        assert response.json()["request_id"] == custom_id

    def test_tectonic_unavailable_logs_warning_and_exposes_demo_stub(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Verify falling back from unavailable Tectonic logs a warning and reports demo_stub."""
        monkeypatch.setattr("nestor.adapters.inbound.web.runtime.shutil.which", lambda _: None)
        monkeypatch.setenv("NESTOR_TECTONIC_BINARY_PATH", "nonexistent-tectonic-binary")

        with (
            caplog.at_level(logging.WARNING, logger="nestor.adapters.inbound.web.runtime"),
            _make_test_client(pipeline_mode="demo", use_real_tectonic=True) as client,
        ):
            response = client.get("/health")

        assert response.status_code == 200
        assert response.json()["compiler_mode"] == "demo_stub"
        assert any(
            "falling back to _DemoTexCompiler" in record.message for record in caplog.records
        )

    def test_health_replaces_unsafe_request_id(self) -> None:
        """Verify malformed or oversized X-Request-ID is replaced with a fresh UUID4."""
        unsafe_id = "bad id with spaces; DROP"
        with _make_test_client() as client:
            response = client.get("/health", headers={"X-Request-ID": unsafe_id})

        assert response.status_code == 200
        returned_id = response.headers["X-Request-ID"]
        assert returned_id != unsafe_id
        assert uuid.UUID(returned_id).version == 4
        assert response.json()["request_id"] == returned_id

    def test_health_supports_custom_request_id_header(self) -> None:
        """Verify configurable request_id_header propagates end-to-end."""
        with _make_test_client(request_id_header="X-Correlation-ID") as client:
            response = client.get("/health", headers={"X-Correlation-ID": "corr-42"})

        assert response.status_code == 200
        assert response.headers["X-Correlation-ID"] == "corr-42"
        assert response.json()["request_id"] == "corr-42"


class TestCorsMiddleware:
    """Verifies CORS headers and middleware ordering with RequestIdMiddleware."""

    def test_cors_allows_configured_origin_and_exposes_request_id(self) -> None:
        """Verify allowed origin receives CORS headers on GET and OPTIONS preflight."""
        with _make_test_client() as client:
            preflight = client.options(
                "/health",
                headers={
                    "Origin": "https://ui.nestor.local",
                    "Access-Control-Request-Method": "GET",
                },
            )
            assert preflight.status_code == 200
            assert preflight.headers["access-control-allow-origin"] == "https://ui.nestor.local"
            assert "X-Request-ID" in preflight.headers

            response = client.get(
                "/health",
                headers={"Origin": "https://ui.nestor.local"},
            )
            assert response.status_code == 200
            assert response.headers["access-control-allow-origin"] == "https://ui.nestor.local"
            assert "X-Request-ID" in response.headers["access-control-expose-headers"]

    def test_cors_rejects_disallowed_origin_while_keeping_request_id(self) -> None:
        """Verify disallowed origins omit allow-origin header yet preserve Request ID."""
        with _make_test_client() as client:
            response = client.get(
                "/health",
                headers={"Origin": "https://evil.example.com"},
            )

        assert response.status_code == 200
        assert "access-control-allow-origin" not in response.headers
        assert "X-Request-ID" in response.headers


class TestWebArchitectureIsolation:
    """Verifies the web adapter stays optional and decoupled from Nestor core."""

    def test_core_imports_do_not_load_web_framework(self) -> None:
        """Verify importing core Nestor packages does not pull FastAPI or Uvicorn."""
        probe = (
            "import sys; "
            "import nestor, nestor.core.config, nestor.domain.contracts.dtc, "
            "nestor.ports, nestor.pipeline; "
            "loaded = sorted(m for m in ('fastapi', 'starlette', 'uvicorn', "
            "'pydantic_settings', 'nestor.adapters.inbound.web') if m in sys.modules); "
            "assert not loaded, f'Unexpected web modules loaded by core: {loaded}'"
        )
        result = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr

    def test_web_dependencies_live_in_optional_extras(self) -> None:
        """Verify pyproject.toml keeps web packages out of core [project].dependencies."""
        pyproject_path = Path(__file__).resolve().parents[5] / "pyproject.toml"
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))

        core_deps = [dep.lower() for dep in data["project"]["dependencies"]]
        for pkg in ("fastapi", "uvicorn", "pydantic-settings"):
            assert all(not dep.startswith(pkg) for dep in core_deps), (
                f"{pkg} must remain an optional extra, not a core dependency."
            )

        web_extras = [dep.lower() for dep in data["project"]["optional-dependencies"]["web"]]
        assert any(dep.startswith("fastapi") for dep in web_extras)
        assert any(dep.startswith("pydantic-settings") for dep in web_extras)
        assert any(dep.startswith("python-multipart") for dep in web_extras)
        assert any(dep.startswith("uvicorn") for dep in web_extras)

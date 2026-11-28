"""Unit tests for type-safe WebServerSettings."""

import pytest
from pydantic import ValidationError

import nestor
from nestor.adapters.inbound.web.settings import (
    Environment,
    LogFormat,
    LogLevel,
    WebServerSettings,
    get_settings,
)


class TestWebServerSettings:
    """Verifies environment loading, validation invariants, and defaults."""

    def test_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Verify safe defaults when no NESTOR_WEB_* overrides are present."""
        for key in (
            "NESTOR_WEB_APP_NAME",
            "NESTOR_WEB_ENVIRONMENT",
            "NESTOR_WEB_HOST",
            "NESTOR_WEB_PORT",
            "NESTOR_WEB_LOG_LEVEL",
            "NESTOR_WEB_LOG_FORMAT",
        ):
            monkeypatch.delenv(key, raising=False)

        settings = WebServerSettings(_env_file=None)  # type: ignore[call-arg]
        assert settings.app_name == "Nestor API"
        assert settings.app_version == nestor.__version__
        assert settings.environment is Environment.DEVELOPMENT
        assert settings.host == "127.0.0.1"
        assert settings.port == 8000
        assert settings.log_level is LogLevel.INFO
        assert settings.log_format is LogFormat.TEXT
        assert settings.request_id_header == "X-Request-ID"

    def test_environment_overrides_and_case_normalization(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify NESTOR_WEB_* env vars override fields with type coercion."""
        monkeypatch.setenv("NESTOR_WEB_ENVIRONMENT", "PRODUCTION")
        monkeypatch.setenv("NESTOR_WEB_HOST", "0.0.0.0")
        monkeypatch.setenv("NESTOR_WEB_PORT", "9090")
        monkeypatch.setenv("NESTOR_WEB_LOG_LEVEL", "debug")
        monkeypatch.setenv("NESTOR_WEB_LOG_FORMAT", "JSON")
        monkeypatch.setenv("NESTOR_WEB_CORS_ALLOW_ORIGINS", '["https://app.nestor.dev"]')
        monkeypatch.setenv("GEMINI_API_KEY", "unrelated-core-secret")

        settings = WebServerSettings(_env_file=None)  # type: ignore[call-arg]
        assert settings.environment is Environment.PRODUCTION
        assert settings.host == "0.0.0.0"
        assert settings.port == 9090
        assert settings.log_level is LogLevel.DEBUG
        assert settings.log_format is LogFormat.JSON
        assert settings.cors_allow_origins == ["https://app.nestor.dev"]

    def test_invalid_port_rejected(self) -> None:
        """Verify out-of-range TCP port numbers fail validation."""
        with pytest.raises(ValidationError):
            WebServerSettings(_env_file=None, port=0)  # type: ignore[call-arg]
        with pytest.raises(ValidationError):
            WebServerSettings(_env_file=None, port=70000)  # type: ignore[call-arg]

    def test_wildcard_cors_with_credentials_rejected(self) -> None:
        """Verify CORS wildcard '*' cannot be combined with allow_credentials=True."""
        with pytest.raises(ValidationError, match="cors_allow_origins"):
            WebServerSettings(
                _env_file=None,  # type: ignore[call-arg]
                cors_allow_origins=["*"],
                cors_allow_credentials=True,
            )

        settings = WebServerSettings(
            _env_file=None,  # type: ignore[call-arg]
            cors_allow_origins=["*"],
            cors_allow_credentials=False,
        )
        assert settings.cors_allow_origins == ["*"]

    def test_invalid_request_id_header_rejected(self) -> None:
        """Verify empty or whitespace-containing request_id_header fails validation."""
        with pytest.raises(ValidationError, match="request_id_header"):
            WebServerSettings(
                _env_file=None,  # type: ignore[call-arg]
                request_id_header="X Bad Header",
            )

    def test_get_settings_cache_returns_singleton(self) -> None:
        """Verify get_settings caches instance until explicitly cleared."""
        get_settings.cache_clear()
        try:
            first = get_settings()
            second = get_settings()
            assert first is second
        finally:
            get_settings.cache_clear()

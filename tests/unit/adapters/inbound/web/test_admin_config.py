"""API tests for /api/v1/admin/config, secret masking, audit logging, and admin auth."""

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from nestor.adapters.inbound.web.app import create_app
from nestor.adapters.inbound.web.env_service import EnvService
from nestor.adapters.inbound.web.routes.admin_config import mask_database_url, mask_secret
from nestor.adapters.inbound.web.settings import Environment, LogLevel, WebServerSettings


def _make_client(
    *,
    admin_token: str | None = "super-secret-admin-token",
    environment: Environment = Environment.TEST,
    database_url: str | None = None,
    env_file: Path | None = None,
) -> TestClient:
    settings = WebServerSettings(
        _env_file=None,  # type: ignore[call-arg]
        environment=environment,
        log_level=LogLevel.INFO,
        admin_token=admin_token,  # type: ignore[arg-type]
        database_url=database_url,
    )
    env_service = EnvService(env_path=env_file) if env_file is not None else None
    app = create_app(settings=settings, env_service=env_service)
    return TestClient(app)


class TestMaskingHelpers:
    """Unit tests for secret and database DSN masking helpers."""

    def test_mask_secret_handles_none_short_and_long_values(self) -> None:
        """Short secrets are fully masked; longer secrets retain only 4-char ends."""
        assert mask_secret(None) is None
        assert mask_secret("   ") is None
        assert mask_secret("short") == "********"
        assert mask_secret("12345678") == "********"
        assert mask_secret("sk-or-v1-abcdef123456") == "sk-o***3456"

    def test_mask_database_url_redacts_password_and_sensitive_query_params(self) -> None:
        """Database URLs mask userinfo passwords and sensitive query parameters."""
        assert mask_database_url(None) is None
        assert mask_database_url("") is None

        masked = mask_database_url(
            "postgresql+asyncpg://nestor:TopSecretPass@db.internal:5432/nestor"
            "?sslmode=require&password=QuerySecret"
        )
        assert masked is not None
        assert "TopSecretPass" not in masked
        assert "QuerySecret" not in masked
        assert masked == (
            "postgresql+asyncpg://nestor:***@db.internal:5432/nestor"
            "?sslmode=require&password=%2A%2A%2A"
        )


class TestAdminAuthGuard:
    """Tests for configurable admin authentication across all /api/v1/admin/* routes."""

    @pytest.mark.parametrize(
        ("method", "path"),
        [
            ("GET", "/api/v1/admin/config"),
            ("PATCH", "/api/v1/admin/config"),
            ("GET", "/api/v1/admin/stats"),
            ("GET", "/api/v1/admin/logs"),
        ],
    )
    def test_missing_credentials_returns_401(self, method: str, path: str) -> None:
        """All /api/v1/admin/* HTTP routes return 401 when admin_token is set and header is missing."""
        with _make_client(admin_token="top-secret-token") as client:
            response = client.request(method, path, json={} if method == "PATCH" else None)

        assert response.status_code == 401
        assert response.headers.get("www-authenticate") == "Bearer"

    @pytest.mark.parametrize(
        ("method", "path"),
        [
            ("GET", "/api/v1/admin/config"),
            ("PATCH", "/api/v1/admin/config"),
            ("GET", "/api/v1/admin/stats"),
            ("GET", "/api/v1/admin/logs"),
        ],
    )
    def test_invalid_token_returns_403(self, method: str, path: str) -> None:
        """Invalid X-Admin-Token or Bearer token returns 403 Forbidden."""
        with _make_client(admin_token="top-secret-token") as client:
            resp_header = client.request(
                method,
                path,
                headers={"X-Admin-Token": "wrong-token"},
                json={} if method == "PATCH" else None,
            )
            resp_bearer = client.request(
                method,
                path,
                headers={"Authorization": "Bearer wrong-token"},
                json={} if method == "PATCH" else None,
            )

        assert resp_header.status_code == 403
        assert resp_bearer.status_code == 403

    def test_production_without_admin_token_fails_closed_with_403(self) -> None:
        """Production environment denies admin access when admin_token is unset."""
        with _make_client(admin_token=None, environment=Environment.PRODUCTION) as client:
            response = client.get("/api/v1/admin/config")

        assert response.status_code == 403

    def test_accepts_x_admin_token_and_bearer_token(self) -> None:
        """Valid X-Admin-Token and Authorization: Bearer headers grant access."""
        with _make_client(admin_token="top-secret-token") as client:
            resp1 = client.get(
                "/api/v1/admin/config",
                headers={"X-Admin-Token": "top-secret-token"},
            )
            resp2 = client.get(
                "/api/v1/admin/stats",
                headers={"Authorization": "Bearer top-secret-token"},
            )

        assert resp1.status_code == 200
        assert resp2.status_code == 200

    def test_ws_admin_logs_enforces_admin_token(self) -> None:
        """WS /api/v1/admin/logs/ws rejects unauthorized connections and accepts valid token."""
        with _make_client(admin_token="ws-secret-token") as client:
            with (
                pytest.raises(WebSocketDisconnect),
                client.websocket_connect("/api/v1/admin/logs/ws"),
            ):
                pass

            with client.websocket_connect(
                "/api/v1/admin/logs/ws?tail=0",
                headers={"X-Admin-Token": "ws-secret-token"},
            ) as ws:
                ws.send_text("ping")
                pong = ws.receive_json()
                assert pong["type"] == "pong"


class TestAdminConfigEndpoints:
    """Tests for GET/PATCH /api/v1/admin/config, secret masking, and audit logging."""

    def test_get_admin_config_masks_all_sensitive_secrets(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """GET /api/v1/admin/config masks API keys, admin token, and database credentials."""
        monkeypatch.setenv("GEMINI_API_KEY", "AIzaSySecretGeminiKey9876")
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-supersecret9999")
        monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-public1234")
        monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-secret5678")

        db_dsn = "postgresql+asyncpg://nestor_admin:UltraSecretDbPass@pg.local:5432/nestor_prod"
        admin_secret = "AdminTokenSecretValue1234"
        monkeypatch.setenv("DATABASE_URL", db_dsn)

        with _make_client(admin_token=admin_secret) as client:
            response = client.get(
                "/api/v1/admin/config",
                headers={"X-Admin-Token": admin_secret},
            )

        assert response.status_code == 200
        raw_text = response.text
        for secret in (
            "AIzaSySecretGeminiKey9876",
            "sk-or-v1-supersecret9999",
            "pk-lf-public1234",
            "sk-lf-secret5678",
            "UltraSecretDbPass",
            admin_secret,
        ):
            assert secret not in raw_text

        body = response.json()
        assert body["secrets"] == {
            "admin_token": "Admi***1234",
            "database_url": "postgresql+asyncpg://nestor_admin:***@pg.local:5432/nestor_prod",
            "gemini_api_key": "AIza***9876",
            "openrouter_api_key": "sk-o***9999",
            "langfuse_public_key": "pk-l***1234",
            "langfuse_secret_key": "sk-l***5678",
        }
        assert body["config"]["log_level"] == "INFO"
        assert "log_level" in body["whitelist"]

    def test_patch_admin_config_updates_settings_and_records_audit_log(self) -> None:
        """PATCH /api/v1/admin/config persists overrides and emits a nestor.audit log entry."""
        headers = {
            "Authorization": "Bearer admin-audit-token",
            "X-Request-ID": "req-audit-001",
        }
        with _make_client(admin_token="admin-audit-token") as client:
            patch_resp = client.patch(
                "/api/v1/admin/config",
                headers=headers,
                json={
                    "log_level": "DEBUG",
                    "fps": 2.0,
                    "llm_drafting_model": "anthropic/claude-sonnet-4",
                    "hitl_pause_before_completion": True,
                },
            )
            assert patch_resp.status_code == 200
            patched: dict[str, Any] = patch_resp.json()
            assert patched["config"]["log_level"] == "DEBUG"
            assert patched["config"]["fps"] == 2.0
            assert patched["config"]["llm_drafting_model"] == "anthropic/claude-sonnet-4"
            assert patched["config"]["hitl_pause_before_completion"] is True
            assert patched["overrides"] == {
                "log_level": "DEBUG",
                "fps": 2.0,
                "llm_drafting_model": "anthropic/claude-sonnet-4",
                "hitl_pause_before_completion": True,
            }
            # Admin token itself remains masked in the response
            assert patched["secrets"]["admin_token"] == "admi***oken"
            assert "admin-audit-token" not in patch_resp.text

            # Verify audit log entry is captured in RingBufferLogHandler
            logs_resp = client.get(
                "/api/v1/admin/logs",
                headers={"X-Admin-Token": "admin-audit-token"},
                params={"logger": "nestor.audit"},
            )
            assert logs_resp.status_code == 200
            items = logs_resp.json()["items"]
            assert len(items) >= 1
            latest = items[0]
            assert latest["logger"] == "nestor.audit"
            assert latest["request_id"] == "req-audit-001"
            assert "actor=admin" in latest["message"]
            assert "fps" in latest["message"]
            assert "log_level" in latest["message"]
            assert "llm_drafting_model" in latest["message"]

    def test_patch_admin_config_rejects_non_whitelisted_fields(self) -> None:
        """PATCH /api/v1/admin/config rejects non-whitelisted fields such as database_url."""
        with _make_client(admin_token="admin-secret-token") as client:
            resp = client.patch(
                "/api/v1/admin/config",
                headers={"X-Admin-Token": "admin-secret-token"},
                json={"database_url": "postgresql://attacker:pw@evil/db"},
            )
        assert resp.status_code == 422

    def test_patch_admin_config_partial_single_setting_and_float_fps(self) -> None:
        """PATCH /api/v1/admin/config succeeds for single-field updates and fractional fps."""
        headers = {"X-Admin-Token": "admin-partial-token"}
        with _make_client(admin_token="admin-partial-token") as client:
            single_resp = client.patch(
                "/api/v1/admin/config",
                headers=headers,
                json={"log_level": "WARNING"},
            )
            assert single_resp.status_code == 200
            single_body = single_resp.json()
            assert single_body["config"]["log_level"] == "WARNING"
            assert single_body["config"]["fps"] == 0.5
            assert single_body["config"]["segment_duration"] == 300.0
            assert single_body["overrides"] == {"log_level": "WARNING"}

            fps_resp = client.patch(
                "/api/v1/admin/config",
                headers=headers,
                json={"fps": 0.25},
            )
            assert fps_resp.status_code == 200
            fps_body = fps_resp.json()
            assert fps_body["config"]["fps"] == 0.25
            assert fps_body["config"]["log_level"] == "WARNING"
            assert fps_body["overrides"] == {"log_level": "WARNING", "fps": 0.25}

    def test_put_admin_env_api_key_only_succeeds_without_preprocessing_fields(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Saving only API keys via /api/v1/admin/env succeeds without runtime preprocessing fields."""
        env_file = tmp_path / ".env"
        env_file.write_text("GEMINI_API_KEY=old-key\n", encoding="utf-8")
        monkeypatch.setenv("GEMINI_API_KEY", "old-key")

        headers = {"X-Admin-Token": "admin-env-token"}
        with _make_client(admin_token="admin-env-token", env_file=env_file) as client:
            env_resp = client.put(
                "/api/v1/admin/env",
                headers=headers,
                json={"values": {"GEMINI_API_KEY": "AIzaSyUpdatedKey1234"}},
            )
            assert env_resp.status_code == 200
            assert env_resp.json()["updated_keys"] == ["GEMINI_API_KEY"]

            cfg_resp = client.get("/api/v1/admin/config", headers=headers)
            assert cfg_resp.status_code == 200
            cfg_body = cfg_resp.json()
            assert cfg_body["config"]["fps"] == 0.5
            assert cfg_body["config"]["segment_duration"] == 300.0

            env_get = client.get("/api/v1/admin/env", headers=headers)
            assert env_get.status_code == 200
            gemini_entry = next(
                item
                for entries in env_get.json()["groups"].values()
                for item in entries
                if item["key"] == "GEMINI_API_KEY"
            )
            assert gemini_entry["masked_value"] == "AIza***1234"

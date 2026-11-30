"""Unit and API tests for .env management service and /api/v1/admin/env endpoints."""

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from nestor.adapters.inbound.web.app import create_app
from nestor.adapters.inbound.web.env_service import (
    ENV_REGISTRY,
    EnvDocument,
    EnvGroup,
    EnvService,
    EnvValidationError,
    EnvVarType,
    ReloadPolicy,
)
from nestor.adapters.inbound.web.settings import Environment, LogLevel, WebServerSettings


def _make_client(
    env_path: Path,
    *,
    admin_token: str | None = "super-secret-admin-token",
    environment: Environment = Environment.TEST,
) -> TestClient:
    settings = WebServerSettings(
        _env_file=None,  # type: ignore[call-arg]
        environment=environment,
        log_level=LogLevel.INFO,
        admin_token=admin_token,  # type: ignore[arg-type]
    )
    app = create_app(settings=settings, env_service=EnvService(env_path=env_path))
    return TestClient(app)


_SAMPLE_ENV = """# ==============================================================================
# Nestor Environment Configuration
# ==============================================================================

# --- Backend Web Adapter ---
NESTOR_WEB_ENVIRONMENT=production
NESTOR_WEB_PORT=8000 # HTTP port
NESTOR_WEB_LOG_LEVEL=INFO
NESTOR_WEB_LOG_FORMAT=json
NESTOR_WEB_PIPELINE_MODE=demo
NESTOR_WEB_USE_REAL_TECTONIC=true
NESTOR_WEB_CORS_ALLOW_ORIGINS=["http://localhost:3000","http://127.0.0.1:3000"]
NESTOR_WEB_AUTO_RUN_MIGRATIONS=true

# --- PostgreSQL Persistence ---
POSTGRES_USER=nestor
POSTGRES_PASSWORD=supersecretdbpass
POSTGRES_DB=nestor
POSTGRES_PORT=5432
NESTOR_WEB_DATABASE_URL=postgresql+asyncpg://nestor:supersecretdbpass@postgres:5432/nestor

# --- Tooling ---
TECTONIC_TIMEOUT=60
FFMPEG_TIMEOUT=600

# --- LLM ---
GEMINI_API_KEY=AIzaSyTestSecretKey123456
OPENROUTER_API_KEY=

# --- Langfuse ---
LANGFUSE_ENABLED=true
LANGFUSE_PUBLIC_KEY=pk-lf-1234567890
LANGFUSE_SECRET_KEY=sk-lf-0987654321
LANGFUSE_HOST=https://cloud.langfuse.com

# --- Frontend ---
FRONTEND_PORT=3000
NEXT_PUBLIC_API_URL=http://localhost:8000/api/v1
NEXT_PUBLIC_WS_URL=
NEXT_PUBLIC_USE_MOCKS=false
"""


class TestEnvRegistry:
    """Verify .env metadata registry covers every key in .env.example."""

    def test_registry_covers_all_env_example_keys(self) -> None:
        """Every key declared in .env.example must be registered with valid metadata."""
        repo_root = Path(__file__).resolve().parents[5]
        example_path = repo_root / ".env.example"
        assert example_path.exists()

        doc = EnvDocument.parse(example_path.read_text(encoding="utf-8"))
        example_keys = set(doc.to_dict().keys())

        assert example_keys.issubset(set(ENV_REGISTRY.keys()))
        assert {meta.group for meta in ENV_REGISTRY.values()} == set(EnvGroup)
        assert {meta.type for meta in ENV_REGISTRY.values()} == set(EnvVarType)
        assert {meta.reload_policy for meta in ENV_REGISTRY.values()} == set(ReloadPolicy)


class TestEnvDocumentParserWriter:
    """Tests for lossless .env parsing and comment/formatting preservation."""

    def test_preserves_comments_blank_lines_inline_comments_and_key_order(self) -> None:
        """Updating values must preserve headers, blank lines, inline comments, and order."""
        doc = EnvDocument.parse(_SAMPLE_ENV)
        updated = doc.apply_updates(
            {
                "NESTOR_WEB_PORT": "9090",
                "NESTOR_WEB_LOG_LEVEL": "DEBUG",
                "TECTONIC_TIMEOUT": "120",
            }
        )
        rendered = updated.render()

        assert "# Nestor Environment Configuration" in rendered
        assert "# --- Backend Web Adapter ---" in rendered
        assert "NESTOR_WEB_PORT=9090 # HTTP port" in rendered
        assert "NESTOR_WEB_LOG_LEVEL=DEBUG" in rendered
        assert "TECTONIC_TIMEOUT=120" in rendered

        # Verify key ordering is unchanged
        original_keys = list(doc.to_dict().keys())
        updated_keys = list(updated.to_dict().keys())
        assert updated_keys == original_keys

        # Verify line count and blank lines are preserved
        assert len(rendered.splitlines()) == len(_SAMPLE_ENV.splitlines())


class TestEnvServiceMaskingAndValidation:
    """Tests for secret masking, unchanged secret preservation, validation, and atomic rollback."""

    def test_masks_secrets_and_avoids_overwriting_when_unchanged(self, tmp_path: Path) -> None:
        """Secrets are masked on read and never overwritten by None, omission, or masked echo."""
        env_file = tmp_path / ".env"
        env_file.write_text(_SAMPLE_ENV, encoding="utf-8")
        service = EnvService(env_path=env_file)

        snapshot = service.read_env()
        by_key = {entry.key: entry for entry in snapshot.entries}

        assert by_key["GEMINI_API_KEY"].is_set is True
        assert by_key["GEMINI_API_KEY"].value is None
        assert by_key["GEMINI_API_KEY"].masked_value == "AIza***3456"

        assert by_key["OPENROUTER_API_KEY"].is_set is False
        assert by_key["OPENROUTER_API_KEY"].value is None
        assert by_key["OPENROUTER_API_KEY"].masked_value is None

        assert by_key["NESTOR_WEB_DATABASE_URL"].is_set is True
        assert by_key["NESTOR_WEB_DATABASE_URL"].value is None
        assert by_key["NESTOR_WEB_DATABASE_URL"].masked_value == (
            "postgresql+asyncpg://nestor:***@postgres:5432/nestor"
        )

        # Update non-secret + pass back masked secret + None secret
        result = service.update_env(
            {
                "NESTOR_WEB_PORT": "8080",
                "GEMINI_API_KEY": "AIza***3456",
                "POSTGRES_PASSWORD": None,
                "NESTOR_WEB_DATABASE_URL": "postgresql+asyncpg://nestor:***@postgres:5432/nestor",
            }
        )

        assert result.updated_keys == ["NESTOR_WEB_PORT"]
        assert result.restart_required is True
        assert result.backup_created is True
        assert service.backup_path.exists()
        assert service.backup_path.read_text(encoding="utf-8") == _SAMPLE_ENV

        persisted = EnvDocument.parse(env_file.read_text(encoding="utf-8")).to_dict()
        assert persisted["NESTOR_WEB_PORT"] == "8080"
        assert persisted["GEMINI_API_KEY"] == "AIzaSyTestSecretKey123456"
        assert persisted["POSTGRES_PASSWORD"] == "supersecretdbpass"
        assert persisted["NESTOR_WEB_DATABASE_URL"] == (
            "postgresql+asyncpg://nestor:supersecretdbpass@postgres:5432/nestor"
        )

    @pytest.mark.parametrize(
        ("updates", "expected_error_key"),
        [
            ({"NESTOR_WEB_PORT": "70000"}, "NESTOR_WEB_PORT"),
            ({"NESTOR_WEB_PORT": "not-an-int"}, "NESTOR_WEB_PORT"),
            ({"NESTOR_WEB_ENVIRONMENT": "invalid_env"}, "NESTOR_WEB_ENVIRONMENT"),
            ({"NESTOR_WEB_CORS_ALLOW_ORIGINS": "not-json"}, "NESTOR_WEB_CORS_ALLOW_ORIGINS"),
            ({"NESTOR_WEB_CORS_ALLOW_ORIGINS": '["*"]'}, "NESTOR_WEB_CORS_ALLOW_ORIGINS"),
            ({"TECTONIC_TIMEOUT": "0"}, "TECTONIC_TIMEOUT"),
            ({"FFMPEG_TIMEOUT": "-10"}, "FFMPEG_TIMEOUT"),
            ({"LANGFUSE_HOST": ""}, "LANGFUSE_HOST"),
            ({"POSTGRES_PORT": "99999"}, "POSTGRES_PORT"),
            ({"FRONTEND_PORT": "0"}, "FRONTEND_PORT"),
            ({"UNKNOWN_ARBITRARY_KEY": "foo"}, "UNKNOWN_ARBITRARY_KEY"),
        ],
    )
    def test_rejects_invalid_values_without_modifying_files(
        self,
        tmp_path: Path,
        updates: dict[str, str],
        expected_error_key: str,
    ) -> None:
        """Dry-run validation rejects invalid config and leaves .env and .env.bak untouched."""
        env_file = tmp_path / ".env"
        env_file.write_text(_SAMPLE_ENV, encoding="utf-8")
        service = EnvService(env_path=env_file)

        with pytest.raises(EnvValidationError) as exc_info:
            service.update_env(updates)

        assert any(err.key == expected_error_key for err in exc_info.value.errors)
        assert env_file.read_text(encoding="utf-8") == _SAMPLE_ENV
        assert not service.backup_path.exists()

    def test_atomic_rollback_on_replace_failure(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """If os.replace fails when writing .env, original .env remains intact and temp files are cleaned."""
        env_file = tmp_path / ".env"
        env_file.write_text(_SAMPLE_ENV, encoding="utf-8")
        service = EnvService(env_path=env_file)

        real_replace = Path.replace

        def failing_replace(self_path: Path, target: Path | str) -> Path:
            if Path(target) == env_file:
                raise OSError("Simulated disk failure")
            return real_replace(self_path, target)

        monkeypatch.setattr(Path, "replace", failing_replace)

        with pytest.raises(OSError, match="Simulated disk failure"):
            service.update_env({"NESTOR_WEB_PORT": "8123"})

        # Original .env is completely untouched
        assert env_file.read_text(encoding="utf-8") == _SAMPLE_ENV
        # No leftover .tmp files in directory
        tmp_files = [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
        assert tmp_files == []


class TestAdminEnvEndpoints:
    """API tests for GET /api/v1/admin/env and PUT /api/v1/admin/env."""

    def test_admin_auth_guard_enforced(self, tmp_path: Path) -> None:
        """Both GET and PUT /api/v1/admin/env require valid admin credentials."""
        env_file = tmp_path / ".env"
        env_file.write_text(_SAMPLE_ENV, encoding="utf-8")

        with _make_client(env_file, admin_token="top-secret") as client:
            assert client.get("/api/v1/admin/env").status_code == 401
            assert client.put("/api/v1/admin/env", json={"values": {}}).status_code == 401
            assert (
                client.get(
                    "/api/v1/admin/env",
                    headers={"X-Admin-Token": "wrong"},
                ).status_code
                == 403
            )
            assert (
                client.put(
                    "/api/v1/admin/env",
                    headers={"Authorization": "Bearer wrong"},
                    json={"values": {}},
                ).status_code
                == 403
            )

        with _make_client(env_file, admin_token=None, environment=Environment.PRODUCTION) as client:
            assert client.get("/api/v1/admin/env").status_code == 403

    def test_get_and_put_admin_env_happy_path_and_422(self, tmp_path: Path) -> None:
        """GET returns grouped masked env; PUT validates, backs up, updates, and rejects invalid input."""
        env_file = tmp_path / ".env"
        env_file.write_text(_SAMPLE_ENV, encoding="utf-8")

        with _make_client(env_file, admin_token="top-secret") as client:
            headers = {"Authorization": "Bearer top-secret"}

            get_resp = client.get("/api/v1/admin/env", headers=headers)
            assert get_resp.status_code == 200
            body: dict[str, Any] = get_resp.json()
            assert body["env_file_exists"] is True
            assert set(body["groups"].keys()) == {g.value for g in EnvGroup}

            # Verify secret is masked in HTTP response
            llm_entries = {e["key"]: e for e in body["groups"]["LLM"]}
            assert llm_entries["GEMINI_API_KEY"]["is_set"] is True
            assert llm_entries["GEMINI_API_KEY"]["value"] is None
            assert llm_entries["GEMINI_API_KEY"]["masked_value"] == "AIza***3456"

            # Hot-reload update only (NESTOR_WEB_LOG_LEVEL)
            put_hot = client.put(
                "/api/v1/admin/env",
                headers=headers,
                json={"values": {"NESTOR_WEB_LOG_LEVEL": "DEBUG"}},
            )
            assert put_hot.status_code == 200
            hot_data = put_hot.json()
            assert hot_data["updated_keys"] == ["NESTOR_WEB_LOG_LEVEL"]
            assert hot_data["restart_required"] is False
            assert hot_data["backup_created"] is True

            # Invalid update returns 422 without modifying .env
            put_bad = client.put(
                "/api/v1/admin/env",
                headers=headers,
                json={"values": {"NESTOR_WEB_PORT": "99999"}},
            )
            assert put_bad.status_code == 422
            assert put_bad.json()["detail"]["errors"][0]["key"] == "NESTOR_WEB_PORT"

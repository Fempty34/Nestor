"""Admin HTTP endpoints for inspecting and safely updating runtime configuration."""

import json
import logging
import os
from typing import Annotated, Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from fastapi import APIRouter, Depends, Request, status
from pydantic import BaseModel, ConfigDict, Field

from nestor.adapters.inbound.web.auth import require_admin_access
from nestor.adapters.inbound.web.logging import set_nestor_log_level
from nestor.adapters.inbound.web.settings import WebServerSettings
from nestor.adapters.outbound.storage.runtime_config_store import RuntimeConfigStore
from nestor.core.config.runtime import (
    RUNTIME_CONFIG_WHITELIST,
    RuntimeConfig,
    RuntimeConfigUpdate,
)

audit_logger = logging.getLogger("nestor.audit")

router = APIRouter(
    prefix="/admin/config",
    tags=["admin"],
    dependencies=[Depends(require_admin_access)],
)

_SENSITIVE_QUERY_KEYS: frozenset[str] = frozenset(
    {"password", "pass", "pwd", "secret", "token", "api_key", "apikey"}
)


def mask_secret(value: str | None) -> str | None:
    """Mask an API key or shared token while preserving minimal non-sensitive context."""
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if len(cleaned) <= 8:
        return "********"
    return f"{cleaned[:4]}***{cleaned[-4:]}"


def mask_database_url(url: str | None) -> str | None:
    """Mask credentials inside a database DSN while keeping scheme, host, and db name."""
    if url is None:
        return None
    cleaned = url.strip()
    if not cleaned:
        return None

    try:
        parsed = urlsplit(cleaned)
    except ValueError:
        return mask_secret(cleaned)

    if not parsed.scheme or not parsed.netloc:
        return mask_secret(cleaned)

    netloc = parsed.netloc
    if parsed.password is not None:
        userinfo = f"{parsed.username}:***" if parsed.username is not None else "***"
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        hostport = f"{host}:{parsed.port}" if parsed.port is not None else host
        netloc = f"{userinfo}@{hostport}"

    query = parsed.query
    if query:
        masked_params = [
            (key, "***" if key.lower() in _SENSITIVE_QUERY_KEYS else val)
            for key, val in parse_qsl(query, keep_blank_values=True)
        ]
        query = urlencode(masked_params)

    return urlunsplit((parsed.scheme, netloc, parsed.path, query, parsed.fragment))


class MaskedSecretsSnapshot(BaseModel):
    """Read-only view of deployment secrets and DSNs with sensitive values masked."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    admin_token: str | None = None
    database_url: str | None = None
    gemini_api_key: str | None = None
    openrouter_api_key: str | None = None
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None


class AdminConfigResponse(BaseModel):
    """Response payload for inspecting and updating admin runtime configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    config: RuntimeConfig
    overrides: dict[str, Any] = Field(default_factory=dict)
    whitelist: list[str] = Field(default_factory=lambda: sorted(RUNTIME_CONFIG_WHITELIST))
    secrets: MaskedSecretsSnapshot


def get_runtime_config_store(request: Request) -> RuntimeConfigStore:
    """Resolve the active ``RuntimeConfigStore`` from FastAPI application state."""
    return request.app.state.runtime_config_store


def get_web_settings(request: Request) -> WebServerSettings:
    """Resolve ``WebServerSettings`` from FastAPI application state."""
    return request.app.state.settings


def _build_masked_secrets(settings: WebServerSettings) -> MaskedSecretsSnapshot:
    admin_secret = settings.admin_token.get_secret_value() if settings.admin_token else None
    db_url = settings.database_url or os.environ.get("DATABASE_URL")
    return MaskedSecretsSnapshot(
        admin_token=mask_secret(admin_secret),
        database_url=mask_database_url(db_url),
        gemini_api_key=mask_secret(os.environ.get("GEMINI_API_KEY")),
        openrouter_api_key=mask_secret(os.environ.get("OPENROUTER_API_KEY")),
        langfuse_public_key=mask_secret(os.environ.get("LANGFUSE_PUBLIC_KEY")),
        langfuse_secret_key=mask_secret(os.environ.get("LANGFUSE_SECRET_KEY")),
    )


@router.get(
    "",
    response_model=AdminConfigResponse,
    status_code=status.HTTP_200_OK,
    summary="Inspect effective runtime configuration and masked deployment secrets",
)
async def get_admin_config(
    store: Annotated[RuntimeConfigStore, Depends(get_runtime_config_store)],
    settings: Annotated[WebServerSettings, Depends(get_web_settings)],
) -> AdminConfigResponse:
    """Return effective runtime configuration, active overrides, and masked secrets."""
    config = await store.get_config()
    overrides = await store.get_overrides()
    return AdminConfigResponse(
        config=config,
        overrides=overrides,
        secrets=_build_masked_secrets(settings),
    )


@router.patch(
    "",
    response_model=AdminConfigResponse,
    status_code=status.HTTP_200_OK,
    summary="Update whitelisted runtime configuration with audit logging",
)
async def patch_admin_config(
    payload: RuntimeConfigUpdate,
    actor: Annotated[str, Depends(require_admin_access)],
    store: Annotated[RuntimeConfigStore, Depends(get_runtime_config_store)],
    settings: Annotated[WebServerSettings, Depends(get_web_settings)],
) -> AdminConfigResponse:
    """Persist partial runtime overrides and emit a structured audit log entry."""
    previous_config = await store.get_config()
    requested_fields = payload.to_overrides()

    updated_config = await store.update_config(payload, updated_by=actor)
    set_nestor_log_level(updated_config.log_level)
    overrides = await store.get_overrides()

    prev_dump = previous_config.model_dump()
    curr_dump = updated_config.model_dump()
    changes: dict[str, dict[str, Any]] = {
        key: {"old": prev_dump.get(key), "new": curr_dump.get(key)}
        for key in sorted(requested_fields)
        if prev_dump.get(key) != curr_dump.get(key)
    }

    audit_logger.info(
        "Admin config updated by actor=%s changed_keys=%s changes=%s",
        actor,
        sorted(changes.keys()),
        json.dumps(changes, sort_keys=True, default=str),
    )

    return AdminConfigResponse(
        config=updated_config,
        overrides=overrides,
        secrets=_build_masked_secrets(settings),
    )

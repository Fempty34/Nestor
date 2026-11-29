"""HTTP endpoints for inspecting and mutating whitelisted runtime settings."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field

from nestor.adapters.inbound.web.logging import set_nestor_log_level
from nestor.adapters.outbound.storage.runtime_config_store import RuntimeConfigStore
from nestor.core.config.runtime import (
    RUNTIME_CONFIG_WHITELIST,
    RuntimeConfig,
    RuntimeConfigUpdate,
)

router = APIRouter(prefix="/config", tags=["config"])


class RuntimeConfigResponse(BaseModel):
    """Response payload containing effective runtime config and active DB/memory overrides."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    config: RuntimeConfig
    overrides: dict[str, Any] = Field(default_factory=dict)
    whitelist: list[str] = Field(default_factory=lambda: sorted(RUNTIME_CONFIG_WHITELIST))


def get_runtime_config_store(request: Request) -> RuntimeConfigStore:
    """Resolve the active ``RuntimeConfigStore`` from FastAPI application state."""
    return request.app.state.runtime_config_store


@router.get(
    "",
    response_model=RuntimeConfigResponse,
    status_code=status.HTTP_200_OK,
    summary="Get effective runtime configuration",
)
async def get_runtime_config(
    store: Annotated[RuntimeConfigStore, Depends(get_runtime_config_store)],
) -> RuntimeConfigResponse:
    """Return effective runtime settings merged from ``.env`` defaults and active overrides."""
    config = await store.get_config()
    overrides = await store.get_overrides()
    return RuntimeConfigResponse(config=config, overrides=overrides)


@router.patch(
    "",
    response_model=RuntimeConfigResponse,
    status_code=status.HTTP_200_OK,
    summary="Update whitelisted mutable runtime settings",
)
async def patch_runtime_config(
    payload: RuntimeConfigUpdate,
    store: Annotated[RuntimeConfigStore, Depends(get_runtime_config_store)],
) -> RuntimeConfigResponse:
    """Persist partial overrides for whitelisted settings without restarting the server."""
    config = await store.update_config(payload)
    set_nestor_log_level(config.log_level)
    overrides = await store.get_overrides()
    return RuntimeConfigResponse(config=config, overrides=overrides)


@router.delete(
    "",
    response_model=RuntimeConfigResponse,
    status_code=status.HTTP_200_OK,
    summary="Reset all runtime configuration overrides to defaults",
)
async def reset_all_runtime_config(
    store: Annotated[RuntimeConfigStore, Depends(get_runtime_config_store)],
) -> RuntimeConfigResponse:
    """Clear all runtime overrides and revert to ``.env`` defaults."""
    config = await store.reset_all()
    set_nestor_log_level(config.log_level)
    return RuntimeConfigResponse(config=config, overrides={})


@router.delete(
    "/{key}",
    response_model=RuntimeConfigResponse,
    status_code=status.HTTP_200_OK,
    summary="Reset a single runtime configuration key to its default",
)
async def reset_runtime_config_key(
    key: str,
    store: Annotated[RuntimeConfigStore, Depends(get_runtime_config_store)],
) -> RuntimeConfigResponse:
    """Remove a single whitelisted override key so it falls back to ``.env`` defaults."""
    if key not in RUNTIME_CONFIG_WHITELIST:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Unsupported or non-whitelisted runtime config key: '{key}'.",
        )
    config = await store.reset_key(key)
    set_nestor_log_level(config.log_level)
    overrides = await store.get_overrides()
    return RuntimeConfigResponse(config=config, overrides=overrides)

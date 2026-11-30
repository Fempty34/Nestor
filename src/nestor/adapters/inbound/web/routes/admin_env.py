"""Admin HTTP endpoints for safely reading, validating, and updating .env configuration."""

import json
import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field

from nestor.adapters.inbound.web.auth import require_admin_access
from nestor.adapters.inbound.web.env_service import (
    ENV_REGISTRY,
    EnvService,
    EnvSnapshot,
    EnvUpdateResult,
    EnvValidationError,
    EnvVarType,
)
from nestor.adapters.inbound.web.logging import set_nestor_log_level
from nestor.adapters.inbound.web.settings import LogLevel

audit_logger = logging.getLogger("nestor.audit")

router = APIRouter(
    prefix="/admin/env",
    tags=["admin"],
    dependencies=[Depends(require_admin_access)],
)


class AdminEnvUpdateRequest(BaseModel):
    """Request payload for updating .env variables."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    values: dict[str, str | None] = Field(
        default_factory=dict,
        description="Mapping of .env variable keys to new string values (or None to leave unchanged).",
    )


def get_env_service(request: Request) -> EnvService:
    """Resolve the active ``EnvService`` from FastAPI application state."""
    return request.app.state.env_service


@router.get(
    "",
    response_model=EnvSnapshot,
    status_code=status.HTTP_200_OK,
    summary="Inspect grouped .env configuration with secrets masked",
)
async def get_admin_env(
    env_service: Annotated[EnvService, Depends(get_env_service)],
) -> EnvSnapshot:
    """Return grouped .env variables with metadata, reload policies, and masked secrets."""
    return env_service.read_env()


@router.put(
    "",
    response_model=EnvUpdateResult,
    status_code=status.HTTP_200_OK,
    summary="Validate and atomically update .env configuration",
)
async def put_admin_env(
    payload: AdminEnvUpdateRequest,
    actor: Annotated[str, Depends(require_admin_access)],
    env_service: Annotated[EnvService, Depends(get_env_service)],
) -> EnvUpdateResult:
    """Dry-run validate and atomically write .env updates with .env.bak backup."""
    try:
        result = env_service.update_env(payload.values)
    except EnvValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={
                "message": str(exc),
                "errors": [err.model_dump() for err in exc.errors],
            },
        ) from exc

    if "NESTOR_WEB_LOG_LEVEL" in result.updated_keys:
        raw_level = payload.values.get("NESTOR_WEB_LOG_LEVEL")
        if raw_level is not None:
            set_nestor_log_level(LogLevel(raw_level.strip().upper()))

    sanitized_changes = {
        key: (
            "***REDACTED***"
            if ENV_REGISTRY[key].type == EnvVarType.SECRET
            else payload.values.get(key)
        )
        for key in result.updated_keys
    }
    audit_logger.info(
        "Admin .env updated by actor=%s updated_keys=%s restart_required=%s changes=%s",
        actor,
        result.updated_keys,
        result.restart_required,
        json.dumps(sanitized_changes, sort_keys=True),
    )
    return result

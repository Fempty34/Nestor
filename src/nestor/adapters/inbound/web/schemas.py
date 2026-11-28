"""Pydantic response schemas for the web adapter endpoints."""

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class HealthStatus(StrEnum):
    """Canonical service health states."""

    OK = "ok"
    DEGRADED = "degraded"


class HealthResponse(BaseModel):
    """Payload returned by the ``GET /health`` liveness endpoint."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: HealthStatus = Field(default=HealthStatus.OK)
    service: str
    version: str
    environment: str
    timestamp: datetime
    request_id: str | None = None

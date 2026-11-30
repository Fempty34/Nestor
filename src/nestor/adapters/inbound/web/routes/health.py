"""Health and readiness probe routes."""

from datetime import UTC, datetime

from fastapi import APIRouter, Request, status

from nestor.adapters.inbound.web.logging import request_id_ctx
from nestor.adapters.inbound.web.runtime import resolve_compiler_mode
from nestor.adapters.inbound.web.schemas import HealthResponse, HealthStatus
from nestor.adapters.inbound.web.settings import WebServerSettings

router = APIRouter(tags=["system"])


@router.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Service health check",
)
async def health_check(request: Request) -> HealthResponse:
    """Return lightweight liveness metadata without invoking external dependencies."""
    settings: WebServerSettings = request.app.state.settings
    request_id = getattr(request.state, "request_id", None)
    if request_id is None:
        ctx_id = request_id_ctx.get()
        request_id = None if ctx_id == "-" else ctx_id

    orchestrator = getattr(request.app.state, "orchestrator", None)
    compiler_mode = resolve_compiler_mode(orchestrator) if orchestrator is not None else "unknown"

    return HealthResponse(
        status=HealthStatus.OK,
        service=settings.app_name,
        version=settings.app_version,
        environment=str(settings.environment),
        compiler_mode=compiler_mode,
        timestamp=datetime.now(UTC),
        request_id=request_id,
    )

"""Admin HTTP endpoint for aggregated lecture processing analytics."""

from typing import Annotated

from fastapi import APIRouter, Depends, status
from starlette.requests import HTTPConnection

from nestor.adapters.inbound.web.auth import require_admin_access
from nestor.adapters.inbound.web.schemas import AdminStatsResponse
from nestor.adapters.outbound.storage.analytics import AnalyticsRepository

router = APIRouter(
    prefix="/admin/stats",
    tags=["admin"],
    dependencies=[Depends(require_admin_access)],
)


def get_analytics_repository(connection: HTTPConnection) -> AnalyticsRepository:
    """Resolve the shared ``AnalyticsRepository`` from FastAPI application state."""
    return connection.app.state.analytics_repository


@router.get(
    "",
    response_model=AdminStatsResponse,
    status_code=status.HTTP_200_OK,
    summary="Get aggregated lecture processing analytics for the admin dashboard",
)
async def get_admin_stats(
    analytics_repo: Annotated[AnalyticsRepository, Depends(get_analytics_repository)],
) -> AdminStatsResponse:
    """Return aggregated session counts, stage durations, error breakdowns, and course distribution."""
    snapshot = await analytics_repo.get_admin_stats()
    return AdminStatsResponse.from_snapshot(snapshot)

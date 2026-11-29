"""HTTP endpoints for listing supported lecture courses."""

from fastapi import APIRouter, status

from nestor.adapters.inbound.web.runtime import DEFAULT_COURSES
from nestor.adapters.inbound.web.schemas import CoursesResponse

router = APIRouter(prefix="/courses", tags=["courses"])


@router.get(
    "",
    response_model=CoursesResponse,
    status_code=status.HTTP_200_OK,
    summary="List available lecture courses",
)
async def list_courses() -> CoursesResponse:
    """Return available courses for dashboard upload and filtering."""
    return CoursesResponse(courses=list(DEFAULT_COURSES))

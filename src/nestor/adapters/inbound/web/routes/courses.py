"""HTTP endpoints for listing supported lecture courses."""

from fastapi import APIRouter, Request, status

from nestor.adapters.inbound.web.schemas import CourseItem, CoursesResponse
from nestor.adapters.outbound.storage.course_repository import (
    CourseRepository,
    InMemoryCourseRepository,
)

router = APIRouter(prefix="/courses", tags=["courses"])


def get_course_repository(request: Request) -> CourseRepository:
    """Resolve the shared ``CourseRepository`` from FastAPI application state."""
    repo: CourseRepository | None = getattr(request.app.state, "course_repository", None)
    return repo if repo is not None else InMemoryCourseRepository()


@router.get(
    "",
    response_model=CoursesResponse,
    status_code=status.HTTP_200_OK,
    summary="List available lecture courses",
)
async def list_courses(request: Request) -> CoursesResponse:
    """Return available courses for dashboard upload and filtering."""
    repo = get_course_repository(request)
    records = await repo.list_courses()
    return CoursesResponse(
        courses=[CourseItem(id=record.id, name=record.name) for record in records]
    )

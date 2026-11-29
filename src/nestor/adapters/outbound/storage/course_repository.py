"""Course metadata persistence repositories (in-memory and PostgreSQL)."""

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from nestor.adapters.outbound.storage.models import CourseModel


class CourseRecord(BaseModel):
    """Persistent course catalog entry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    description: str | None = None
    language: str = "en"


DEFAULT_COURSE_RECORDS: tuple[CourseRecord, ...] = (
    CourseRecord(id="math-analysis", name="Mathematical Analysis"),
    CourseRecord(id="linear-algebra", name="Linear Algebra"),
    CourseRecord(id="discrete-math", name="Discrete Math"),
)


@runtime_checkable
class CourseRepository(Protocol):
    """Structural contract for reading and persisting course metadata."""

    async def list_courses(self) -> list[CourseRecord]: ...

    async def get_course(self, course_id: str) -> CourseRecord | None: ...

    async def upsert_course(
        self,
        course_id: str,
        *,
        name: str,
        description: str | None = None,
        language: str = "en",
    ) -> CourseRecord: ...


class InMemoryCourseRepository:
    """In-memory course catalog fallback when PostgreSQL is not configured."""

    def __init__(self, initial_courses: Sequence[CourseRecord] = DEFAULT_COURSE_RECORDS) -> None:
        self._courses: dict[str, CourseRecord] = {c.id: c for c in initial_courses}

    async def list_courses(self) -> list[CourseRecord]:
        return list(self._courses.values())

    async def get_course(self, course_id: str) -> CourseRecord | None:
        return self._courses.get(course_id)

    async def upsert_course(
        self,
        course_id: str,
        *,
        name: str,
        description: str | None = None,
        language: str = "en",
    ) -> CourseRecord:
        record = CourseRecord(
            id=course_id,
            name=name,
            description=description,
            language=language,
        )
        self._courses[course_id] = record
        return record


class PostgresCourseRepository:
    """Async SQLAlchemy/PostgreSQL repository for course metadata."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def list_courses(self) -> list[CourseRecord]:
        async with self._session_factory() as db:
            result = await db.execute(select(CourseModel).order_by(CourseModel.created_at.asc()))
            rows = result.scalars().all()
            return [
                CourseRecord(
                    id=row.id,
                    name=row.name,
                    description=row.description,
                    language=row.language,
                )
                for row in rows
            ]

    async def get_course(self, course_id: str) -> CourseRecord | None:
        async with self._session_factory() as db:
            row = await db.get(CourseModel, course_id)
            if row is None:
                return None
            return CourseRecord(
                id=row.id,
                name=row.name,
                description=row.description,
                language=row.language,
            )

    async def upsert_course(
        self,
        course_id: str,
        *,
        name: str,
        description: str | None = None,
        language: str = "en",
    ) -> CourseRecord:
        now = datetime.now(UTC)
        async with self._session_factory() as db:
            stmt = (
                pg_insert(CourseModel)
                .values(
                    id=course_id,
                    name=name,
                    description=description,
                    language=language,
                    created_at=now,
                    updated_at=now,
                )
                .on_conflict_do_update(
                    index_elements=[CourseModel.id],
                    set_={
                        "name": name,
                        "description": description,
                        "language": language,
                        "updated_at": now,
                    },
                )
            )
            await db.execute(stmt)
            await db.commit()
        return CourseRecord(
            id=course_id,
            name=name,
            description=description,
            language=language,
        )

    async def seed_defaults(
        self,
        defaults: Sequence[CourseRecord] = DEFAULT_COURSE_RECORDS,
    ) -> None:
        """Idempotently insert default courses if they do not yet exist."""
        now = datetime.now(UTC)
        async with self._session_factory() as db:
            for course in defaults:
                stmt = (
                    pg_insert(CourseModel)
                    .values(
                        id=course.id,
                        name=course.name,
                        description=course.description,
                        language=course.language,
                        created_at=now,
                        updated_at=now,
                    )
                    .on_conflict_do_nothing(index_elements=[CourseModel.id])
                )
                await db.execute(stmt)
            await db.commit()

"""Runtime configuration persistence stores (in-memory and PostgreSQL)."""

import asyncio
import logging
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from nestor.adapters.outbound.storage.models import RuntimeConfigModel
from nestor.core.config.runtime import (
    RUNTIME_CONFIG_WHITELIST,
    RuntimeConfig,
    RuntimeConfigUpdate,
)

logger = logging.getLogger(__name__)


@runtime_checkable
class RuntimeConfigStore(Protocol):
    """Structural contract for reading and mutating whitelisted runtime settings."""

    async def get_config(self) -> RuntimeConfig: ...

    async def get_overrides(self) -> dict[str, Any]: ...

    async def update_config(
        self,
        updates: RuntimeConfigUpdate | Mapping[str, Any],
        *,
        updated_by: str | None = None,
    ) -> RuntimeConfig: ...

    async def reset_key(self, key: str) -> RuntimeConfig: ...

    async def reset_all(self) -> RuntimeConfig: ...


def _coerce_validated_overrides(
    defaults: RuntimeConfig,
    updates: RuntimeConfigUpdate | Mapping[str, Any],
) -> tuple[dict[str, Any], RuntimeConfig]:
    """Validate incoming partial updates against the whitelist and schema."""
    raw_updates = (
        updates.to_overrides() if isinstance(updates, RuntimeConfigUpdate) else dict(updates)
    )
    unknown_keys = sorted(set(raw_updates) - RUNTIME_CONFIG_WHITELIST)
    if unknown_keys:
        joined = ", ".join(unknown_keys)
        msg = f"Unsupported or non-whitelisted runtime config key(s): {joined}."
        raise ValueError(msg)

    validated = RuntimeConfigUpdate.model_validate(raw_updates).to_overrides()
    resolved = defaults.apply_overrides(validated)
    return validated, resolved


class InMemoryRuntimeConfigStore:
    """In-memory runtime configuration store when PostgreSQL is not configured."""

    def __init__(self, *, defaults: RuntimeConfig | None = None) -> None:
        self._defaults = defaults or RuntimeConfig.from_env()
        self._overrides: dict[str, Any] = {}
        self._lock = asyncio.Lock()

    async def get_config(self) -> RuntimeConfig:
        async with self._lock:
            return self._defaults.apply_overrides(self._overrides)

    async def get_overrides(self) -> dict[str, Any]:
        async with self._lock:
            return dict(self._overrides)

    async def update_config(
        self,
        updates: RuntimeConfigUpdate | Mapping[str, Any],
        *,
        updated_by: str | None = None,
    ) -> RuntimeConfig:
        async with self._lock:
            validated, _ = _coerce_validated_overrides(self._defaults, updates)
            if not validated:
                return self._defaults.apply_overrides(self._overrides)
            candidate_overrides = {**self._overrides, **validated}
            resolved = self._defaults.apply_overrides(candidate_overrides)
            self._overrides = candidate_overrides
            return resolved

    async def reset_key(self, key: str) -> RuntimeConfig:
        if key not in RUNTIME_CONFIG_WHITELIST:
            msg = f"Unsupported or non-whitelisted runtime config key: '{key}'."
            raise ValueError(msg)
        async with self._lock:
            self._overrides.pop(key, None)
            return self._defaults.apply_overrides(self._overrides)

    async def reset_all(self) -> RuntimeConfig:
        async with self._lock:
            self._overrides.clear()
            return self._defaults


class PostgresRuntimeConfigStore:
    """Async SQLAlchemy/PostgreSQL store for whitelisted runtime configuration overrides."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        defaults: RuntimeConfig | None = None,
        cache_ttl_seconds: float = 2.0,
    ) -> None:
        if cache_ttl_seconds < 0.0:
            msg = f"cache_ttl_seconds must be >= 0.0, got {cache_ttl_seconds}."
            raise ValueError(msg)
        self._session_factory = session_factory
        self._defaults = defaults or RuntimeConfig.from_env()
        self._cache_ttl_seconds = cache_ttl_seconds
        self._cached_config: RuntimeConfig | None = None
        self._cached_overrides: dict[str, Any] | None = None
        self._cache_expires_at: float = 0.0
        self._lock = asyncio.Lock()

    def invalidate_cache(self) -> None:
        """Clear cached overrides so the next read queries PostgreSQL."""
        self._cached_config = None
        self._cached_overrides = None
        self._cache_expires_at = 0.0

    def _is_cache_fresh(self) -> bool:
        return (
            self._cache_ttl_seconds > 0.0
            and self._cached_config is not None
            and self._cached_overrides is not None
            and time.monotonic() < self._cache_expires_at
        )

    async def _load_from_db(self) -> tuple[dict[str, Any], RuntimeConfig]:
        async with self._session_factory() as db:
            result = await db.execute(select(RuntimeConfigModel))
            rows = result.scalars().all()

        overrides: dict[str, Any] = {}
        for row in rows:
            if row.key not in RUNTIME_CONFIG_WHITELIST:
                logger.warning("Ignoring unknown runtime_configs key '%s' from database.", row.key)
                continue
            overrides[row.key] = row.value

        resolved = self._defaults.apply_overrides(overrides, ignore_unknown=True)
        if self._cache_ttl_seconds > 0.0:
            self._cached_overrides = dict(overrides)
            self._cached_config = resolved
            self._cache_expires_at = time.monotonic() + self._cache_ttl_seconds
        return overrides, resolved

    async def get_config(self) -> RuntimeConfig:
        async with self._lock:
            if self._is_cache_fresh() and self._cached_config is not None:
                return self._cached_config
            _, resolved = await self._load_from_db()
            return resolved

    async def get_overrides(self) -> dict[str, Any]:
        async with self._lock:
            if self._is_cache_fresh() and self._cached_overrides is not None:
                return dict(self._cached_overrides)
            overrides, _ = await self._load_from_db()
            return overrides

    async def update_config(
        self,
        updates: RuntimeConfigUpdate | Mapping[str, Any],
        *,
        updated_by: str | None = None,
    ) -> RuntimeConfig:
        validated, _ = _coerce_validated_overrides(self._defaults, updates)
        if not validated:
            return await self.get_config()

        now = datetime.now(UTC)
        async with self._lock:
            async with self._session_factory() as db:
                for key, value in validated.items():
                    existing = await db.get(RuntimeConfigModel, key)
                    if existing is None:
                        db.add(
                            RuntimeConfigModel(
                                key=key,
                                value=value,
                                updated_at=now,
                                updated_by=updated_by,
                            )
                        )
                    else:
                        existing.value = value
                        existing.updated_at = now
                        existing.updated_by = updated_by
                await db.commit()
            self.invalidate_cache()
            _, resolved = await self._load_from_db()
            return resolved

    async def reset_key(self, key: str) -> RuntimeConfig:
        if key not in RUNTIME_CONFIG_WHITELIST:
            msg = f"Unsupported or non-whitelisted runtime config key: '{key}'."
            raise ValueError(msg)
        async with self._lock:
            async with self._session_factory() as db:
                await db.execute(delete(RuntimeConfigModel).where(RuntimeConfigModel.key == key))
                await db.commit()
            self.invalidate_cache()
            _, resolved = await self._load_from_db()
            return resolved

    async def reset_all(self) -> RuntimeConfig:
        async with self._lock:
            async with self._session_factory() as db:
                await db.execute(delete(RuntimeConfigModel))
                await db.commit()
            self.invalidate_cache()
            _, resolved = await self._load_from_db()
            return resolved

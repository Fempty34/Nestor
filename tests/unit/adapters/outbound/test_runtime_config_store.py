"""Unit tests for RuntimeConfigStore (InMemory + Postgres), Alembic 0002, logging, and orchestrator wiring."""

import importlib.util
import logging
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from nestor.adapters.inbound.web.app import create_app
from nestor.adapters.inbound.web.logging import configure_logging
from nestor.adapters.inbound.web.settings import PipelineMode, WebServerSettings
from nestor.adapters.outbound.compiler.fake import FakeTexCompiler
from nestor.adapters.outbound.ffmpeg.fake import FakeAudioProcessor
from nestor.adapters.outbound.ffmpeg.fake_video import FakeVideoProcessor
from nestor.adapters.outbound.llm.fake import FakeLlmClient
from nestor.adapters.outbound.llm.fake_multimodal import FakeMultimodalBatchExtractor
from nestor.adapters.outbound.storage.models import RuntimeConfigModel
from nestor.adapters.outbound.storage.runtime_config_store import (
    InMemoryRuntimeConfigStore,
    PostgresRuntimeConfigStore,
)
from nestor.core.config.runtime import RuntimeConfig
from nestor.domain.contracts.dtc import (
    CourseMetadata,
    DTCBlock,
    DTCBlockMetadata,
    LectureDTC,
    TimeRange,
)
from nestor.pipeline.conspect.state import CritiqueReport
from nestor.pipeline.orchestrator import PipelineOrchestrator
from nestor.pipeline.preprocessing import LecturePreprocessor
from nestor.pipeline.session import SessionStatus


def test_alembic_0002_migration_metadata() -> None:
    """Alembic migration 0002_runtime_configs chains cleanly onto 0001_initial_schema."""
    migration_path = (
        Path(__file__).resolve().parents[4] / "migrations" / "versions" / "0002_runtime_configs.py"
    )
    assert migration_path.is_file()
    spec = importlib.util.spec_from_file_location("mig_0002", migration_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.revision == "0002_runtime_configs"
    assert module.down_revision == "0001_initial_schema"
    assert callable(module.upgrade)
    assert callable(module.downgrade)


@pytest.mark.asyncio
async def test_in_memory_runtime_config_store_lifecycle() -> None:
    """InMemoryRuntimeConfigStore applies, persists, resets, and validates overrides."""
    defaults = RuntimeConfig(log_level="INFO", fps=0.5, segment_duration=300.0)
    store = InMemoryRuntimeConfigStore(defaults=defaults)

    initial = await store.get_config()
    assert initial.log_level == "INFO"
    assert await store.get_overrides() == {}

    updated = await store.update_config({"log_level": "debug", "fps": 1.25})
    assert updated.log_level == "DEBUG"
    assert updated.fps == 1.25
    assert await store.get_overrides() == {"log_level": "DEBUG", "fps": 1.25}

    with pytest.raises(ValueError, match="non-whitelisted"):
        await store.update_config({"database_url": "postgresql://bad"})

    after_reset_key = await store.reset_key("fps")
    assert after_reset_key.fps == 0.5
    assert after_reset_key.log_level == "DEBUG"

    after_reset_all = await store.reset_all()
    assert after_reset_all == defaults
    assert await store.get_overrides() == {}


@pytest.mark.asyncio
async def test_postgres_runtime_config_store_round_trip_and_cache() -> None:
    """PostgresRuntimeConfigStore reads DB rows, writes upserts, and invalidates cache."""
    db_rows: dict[str, RuntimeConfigModel] = {}

    class _FakeScalarResult:
        def __init__(self, items: list[RuntimeConfigModel]) -> None:
            self._items = items

        def all(self) -> list[RuntimeConfigModel]:
            return self._items

    class _FakeExecuteResult:
        def __init__(self, items: list[RuntimeConfigModel]) -> None:
            self._items = items

        def scalars(self) -> _FakeScalarResult:
            return _FakeScalarResult(self._items)

    class _FakeAsyncSession:
        async def __aenter__(self) -> "_FakeAsyncSession":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def execute(self, stmt: Any) -> _FakeExecuteResult:
            sql_text = str(stmt)
            if sql_text.startswith("DELETE"):
                compiled = stmt.compile()
                if compiled.params:
                    for val in compiled.params.values():
                        db_rows.pop(val, None)
                else:
                    db_rows.clear()
                return _FakeExecuteResult([])
            return _FakeExecuteResult(list(db_rows.values()))

        async def get(
            self, _model: type[RuntimeConfigModel], key: str
        ) -> RuntimeConfigModel | None:
            return db_rows.get(key)

        def add(self, row: RuntimeConfigModel) -> None:
            db_rows[row.key] = row

        async def commit(self) -> None:
            return None

    session_factory = MagicMock(side_effect=lambda: _FakeAsyncSession())
    defaults = RuntimeConfig(log_level="INFO", fps=0.5)
    store = PostgresRuntimeConfigStore(session_factory, defaults=defaults, cache_ttl_seconds=60.0)

    # Seed an unknown key in DB to verify rolling-upgrade resilience
    db_rows["legacy_removed_key"] = RuntimeConfigModel(key="legacy_removed_key", value=123)
    db_rows["log_level"] = RuntimeConfigModel(key="log_level", value="WARNING")

    cfg = await store.get_config()
    assert cfg.log_level == "WARNING"
    assert cfg.fps == 0.5
    assert session_factory.call_count == 1

    # Second read hits cache
    cached_cfg = await store.get_config()
    assert cached_cfg.log_level == "WARNING"
    assert session_factory.call_count == 1

    # Update invalidates cache and writes to DB
    updated = await store.update_config(
        {"fps": 2.0, "llm_drafting_model": "gemini-2.5-pro"},
        updated_by="admin",
    )
    assert updated.fps == 2.0
    assert updated.llm_drafting_model == "gemini-2.5-pro"
    assert db_rows["fps"].value == 2.0
    assert db_rows["fps"].updated_by == "admin"

    # Reset single key and reset all
    after_key_reset = await store.reset_key("fps")
    assert after_key_reset.fps == 0.5
    assert "fps" not in db_rows

    after_all_reset = await store.reset_all()
    assert after_all_reset == defaults
    assert db_rows == {}


def test_web_config_endpoints_and_dynamic_log_level() -> None:
    """HTTP /config endpoints mutate RuntimeConfigStore and update logging per request."""
    settings = WebServerSettings(
        pipeline_mode=PipelineMode.DEMO,
        log_level="INFO",  # type: ignore[arg-type]
    )
    app = create_app(settings)
    nestor_logger = logging.getLogger("nestor")

    with TestClient(app) as client:
        assert nestor_logger.level == logging.INFO

        get_resp = client.get("/config")
        assert get_resp.status_code == 200
        body = get_resp.json()
        assert body["config"]["log_level"] == "INFO"
        assert body["config"]["pipeline_mode"] == "demo"
        assert body["overrides"] == {}

        patch_resp = client.patch(
            "/api/v1/config",
            json={"log_level": "DEBUG", "fps": 1.5, "hitl_pause_before_completion": True},
        )
        assert patch_resp.status_code == 200
        patched = patch_resp.json()
        assert patched["config"]["log_level"] == "DEBUG"
        assert patched["config"]["fps"] == 1.5
        assert patched["config"]["hitl_pause_before_completion"] is True
        assert nestor_logger.level == logging.DEBUG

        # Subsequent request continues to apply active log level
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert nestor_logger.level == logging.DEBUG

        # Non-whitelisted key is rejected
        bad_patch = client.patch("/config", json={"database_url": "postgresql://nope"})
        assert bad_patch.status_code == 422

        # Reset single key
        del_key = client.delete("/config/fps")
        assert del_key.status_code == 200
        assert del_key.json()["config"]["fps"] == 0.5
        assert del_key.json()["config"]["log_level"] == "DEBUG"

        # Reset all
        del_all = client.delete("/config")
        assert del_all.status_code == 200
        assert del_all.json()["config"]["log_level"] == "INFO"
        assert nestor_logger.level == logging.INFO


def test_configure_logging_accepts_runtime_config_override() -> None:
    """configure_logging honors RuntimeConfig.log_level over static WebServerSettings."""
    settings = WebServerSettings(log_level="INFO")  # type: ignore[arg-type]
    runtime_cfg = RuntimeConfig(log_level="ERROR")
    logger = configure_logging(settings, runtime_config=runtime_cfg)
    assert logger.level == logging.ERROR


@pytest.mark.asyncio
async def test_orchestrator_reads_runtime_config_per_session(tmp_path: Path) -> None:
    """PipelineOrchestrator applies active RuntimeConfig overrides per new session."""
    video_file = tmp_path / "lecture.mp4"
    video_file.write_bytes(b"fake-video")

    audio_proc = FakeAudioProcessor(default_segment_count=1)
    video_proc = FakeVideoProcessor(default_batch_count=1, default_frames_per_batch=2)
    extractor = FakeMultimodalBatchExtractor()
    preprocessor = LecturePreprocessor(
        audio_processor=audio_proc,
        video_processor=video_proc,
        multimodal_extractor=extractor,
    )

    drafting_llm = FakeLlmClient(default_response=r"\section{Intro} Hello world.")
    critic_llm = FakeLlmClient(
        default_response=CritiqueReport(accepted=True, summary="Looks good", issues=[])
    )
    compiler = FakeTexCompiler()
    store = InMemoryRuntimeConfigStore(defaults=RuntimeConfig())

    orchestrator = PipelineOrchestrator(
        preprocessor=preprocessor,
        llm_client=drafting_llm,
        critic_llm_client=critic_llm,
        tex_compiler=compiler,
        runtime_config_store=store,
    )

    # Update runtime config before dispatching session 1
    await store.update_config(
        {
            "fps": 2.0,
            "segment_duration": 120.0,
            "multimodal_model": "gemini-2.5-flash-lite",
            "llm_drafting_model": "openrouter/draft-v2",
            "llm_drafting_temperature": 0.45,
            "llm_critic_model": "openrouter/critic-v2",
            "llm_critic_temperature": 0.1,
            "hitl_pause_before_completion": True,
        }
    )

    session = await orchestrator.execute(
        video_file,
        course_metadata=CourseMetadata(
            course_id="math-101",
            course_title="Math",
            lecture_title="Limits",
            language="en",
        ),
    )

    assert session.status == SessionStatus.HITL_PAUSE
    assert audio_proc.calls[-1].segment_duration == 120.0
    assert video_proc.calls[-1].fps == 2.0
    assert video_proc.calls[-1].batch_duration == 120.0
    assert extractor.call_history[-1].model == "gemini-2.5-flash-lite"
    assert drafting_llm.last_call is not None
    assert drafting_llm.last_call.model == "openrouter/draft-v2"
    assert drafting_llm.last_call.temperature == 0.45
    assert critic_llm.last_call is not None
    assert critic_llm.last_call.model == "openrouter/critic-v2"
    assert critic_llm.last_call.temperature == 0.1

    # Update runtime config again and verify next session sees new overrides
    await store.update_config(
        {
            "hitl_pause_before_completion": False,
            "llm_drafting_model": "openrouter/draft-v3",
            "llm_drafting_temperature": 0.15,
        }
    )
    lecture = LectureDTC(
        course_metadata=CourseMetadata(
            course_id="math-101",
            course_title="Math",
            lecture_title="Derivatives",
            language="en",
        ),
        blocks=[
            DTCBlock(
                index=0,
                time_range=TimeRange(start=0.0, end=10.0),
                board_content="f'(x)",
                lector_speech="Derivative definition.",
                metadata=DTCBlockMetadata(confidence=0.95),
            )
        ],
    )
    session2 = await orchestrator.dispatch_from_lecture(lecture)
    final2 = await orchestrator.wait_for_session(session2.session_id)
    assert final2.status == SessionStatus.COMPLETED
    assert drafting_llm.last_call is not None
    assert drafting_llm.last_call.model == "openrouter/draft-v3"
    assert drafting_llm.last_call.temperature == 0.15

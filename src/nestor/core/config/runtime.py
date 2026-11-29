"""Whitelisted mutable runtime configuration schema and environment defaults."""

import os
from collections.abc import Mapping
from typing import Any, Literal, Protocol, Self, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator

from nestor.core.config.audio import FFmpegConfig
from nestor.core.config.multimodal import GeminiPreprocessConfig
from nestor.core.config.video import VideoConfig

type PipelineModeLiteral = Literal["production", "demo"]
type LogLevelLiteral = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_float_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


def _normalize_optional_str(value: object) -> object:
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned or None
    return value


class RuntimeConfig(BaseModel):
    """Whitelisted runtime settings that can be safely mutated without a server restart."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pipeline_mode: PipelineModeLiteral = Field(
        default="production",
        description="Pipeline adapter wiring mode ('production' or local offline 'demo').",
    )
    log_level: LogLevelLiteral = Field(
        default="INFO",
        description="Active Python logging level for the 'nestor' logger.",
    )
    hitl_pause_after_preprocessing: bool = Field(
        default=False,
        description="Pause in HITL_PAUSE immediately after preprocessing.",
    )
    hitl_pause_on_low_confidence: bool = Field(
        default=False,
        description="Pause in HITL_PAUSE when any DTC block confidence falls below threshold.",
    )
    hitl_pause_before_compile_on_ambiguous_math: bool = Field(
        default=False,
        description="Pause before compilation when ambiguous or low-confidence math is detected.",
    )
    hitl_confidence_threshold: float = Field(
        default=0.75,
        ge=0.0,
        le=1.0,
        description="Minimum DTC block confidence score before flagging for human review.",
    )
    hitl_pause_on_unresolved_critique: bool = Field(
        default=False,
        description="Pause in HITL_PAUSE if drafting budget is exhausted without Critic approval.",
    )
    hitl_pause_before_completion: bool = Field(
        default=False,
        description="Always pause in HITL_PAUSE after compilation for final human sign-off.",
    )
    llm_drafting_model: str | None = Field(
        default=None,
        description="Optional model override for the Drafting node.",
    )
    llm_drafting_temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
        description="Sampling temperature override for the Drafting node.",
    )
    llm_critic_model: str | None = Field(
        default=None,
        description="Optional model override for the Critic node.",
    )
    llm_critic_temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="Sampling temperature override for the Critic node.",
    )
    llm_patcher_model: str | None = Field(
        default=None,
        description="Optional model override for the Patching node.",
    )
    llm_patcher_temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="Sampling temperature override for the Patching node.",
    )
    multimodal_model: str | None = Field(
        default=None,
        description="Optional model override for multimodal preprocessing extraction.",
    )
    fps: float = Field(
        default=0.5,
        gt=0.0,
        le=30.0,
        description="Video frame sampling rate in frames per second.",
    )
    segment_duration: float = Field(
        default=300.0,
        gt=0.0,
        le=3600.0,
        description="Audio/video preprocessing segment duration in seconds.",
    )

    @field_validator("pipeline_mode", mode="before")
    @classmethod
    def _normalize_pipeline_mode(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator(
        "llm_drafting_model",
        "llm_critic_model",
        "llm_patcher_model",
        "multimodal_model",
        mode="before",
    )
    @classmethod
    def _normalize_model_names(cls, value: object) -> object:
        return _normalize_optional_str(value)

    def apply_overrides(
        self,
        overrides: Mapping[str, Any],
        *,
        ignore_unknown: bool = False,
    ) -> "RuntimeConfig":
        """Validate and merge partial overrides onto this ``RuntimeConfig`` snapshot."""
        if not overrides:
            return self

        unknown_keys = sorted(set(overrides) - RUNTIME_CONFIG_WHITELIST)
        if unknown_keys and not ignore_unknown:
            joined = ", ".join(unknown_keys)
            msg = f"Unsupported or non-whitelisted runtime config key(s): {joined}."
            raise ValueError(msg)

        filtered = {k: v for k, v in overrides.items() if k in RUNTIME_CONFIG_WHITELIST}
        if not filtered:
            return self
        merged = self.model_dump()
        merged.update(filtered)
        return RuntimeConfig.model_validate(merged)

    @classmethod
    def from_env(cls, **explicit_defaults: Any) -> Self:
        """Build baseline ``RuntimeConfig`` from ``.env`` / environment settings."""
        video_cfg = VideoConfig.from_env()
        ffmpeg_cfg = FFmpegConfig.from_env()
        preprocess_cfg = GeminiPreprocessConfig()

        segment_raw = os.environ.get("VIDEO_BATCH_DURATION") or os.environ.get(
            "AUDIO_SEGMENT_DURATION"
        )
        segment_duration = (
            float(segment_raw)
            if segment_raw and segment_raw.strip()
            else min(video_cfg.batch_duration, ffmpeg_cfg.segment_duration)
        )

        baseline: dict[str, Any] = {
            "pipeline_mode": os.environ.get("NESTOR_WEB_PIPELINE_MODE", "production"),
            "log_level": os.environ.get("NESTOR_WEB_LOG_LEVEL", "INFO"),
            "hitl_pause_after_preprocessing": _parse_bool_env(
                "NESTOR_WEB_HITL_PAUSE_AFTER_PREPROCESSING", False
            ),
            "hitl_pause_on_low_confidence": _parse_bool_env(
                "NESTOR_HITL_PAUSE_ON_LOW_CONFIDENCE", False
            ),
            "hitl_pause_before_compile_on_ambiguous_math": _parse_bool_env(
                "NESTOR_WEB_HITL_PAUSE_BEFORE_COMPILE_ON_AMBIGUOUS_MATH", False
            ),
            "hitl_confidence_threshold": _parse_float_env("NESTOR_HITL_CONFIDENCE_THRESHOLD", 0.75),
            "hitl_pause_on_unresolved_critique": _parse_bool_env(
                "NESTOR_HITL_PAUSE_ON_UNRESOLVED_CRITIQUE", False
            ),
            "hitl_pause_before_completion": _parse_bool_env(
                "NESTOR_WEB_HITL_PAUSE_BEFORE_COMPLETION", False
            ),
            "llm_drafting_model": os.environ.get("NESTOR_LLM_DRAFTING_MODEL"),
            "llm_drafting_temperature": _parse_float_env("NESTOR_LLM_DRAFTING_TEMPERATURE", 0.2),
            "llm_critic_model": os.environ.get("NESTOR_LLM_CRITIC_MODEL"),
            "llm_critic_temperature": _parse_float_env("NESTOR_LLM_CRITIC_TEMPERATURE", 0.0),
            "llm_patcher_model": os.environ.get("NESTOR_LLM_PATCHER_MODEL"),
            "llm_patcher_temperature": _parse_float_env("NESTOR_LLM_PATCHER_TEMPERATURE", 0.0),
            "multimodal_model": os.environ.get(
                "NESTOR_MULTIMODAL_MODEL", preprocess_cfg.default_model
            ),
            "fps": video_cfg.fps,
            "segment_duration": segment_duration,
        }
        baseline.update(explicit_defaults)
        return cls.model_validate(baseline)


RUNTIME_CONFIG_WHITELIST: frozenset[str] = frozenset(RuntimeConfig.model_fields.keys())


class RuntimeConfigUpdate(BaseModel):
    """Partial update payload for whitelisted mutable runtime settings."""

    model_config = ConfigDict(extra="forbid")

    pipeline_mode: PipelineModeLiteral | None = None
    log_level: LogLevelLiteral | None = None
    hitl_pause_after_preprocessing: bool | None = None
    hitl_pause_on_low_confidence: bool | None = None
    hitl_pause_before_compile_on_ambiguous_math: bool | None = None
    hitl_confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    hitl_pause_on_unresolved_critique: bool | None = None
    hitl_pause_before_completion: bool | None = None
    llm_drafting_model: str | None = None
    llm_drafting_temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    llm_critic_model: str | None = None
    llm_critic_temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    llm_patcher_model: str | None = None
    llm_patcher_temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    multimodal_model: str | None = None
    fps: float | None = Field(default=None, gt=0.0, le=30.0)
    segment_duration: float | None = Field(default=None, gt=0.0, le=3600.0)

    @field_validator("pipeline_mode", mode="before")
    @classmethod
    def _normalize_pipeline_mode(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator(
        "llm_drafting_model",
        "llm_critic_model",
        "llm_patcher_model",
        "multimodal_model",
        mode="before",
    )
    @classmethod
    def _normalize_model_names(cls, value: object) -> object:
        return _normalize_optional_str(value)

    def to_overrides(self) -> dict[str, Any]:
        """Return only explicitly provided fields as a validated override mapping."""
        return self.model_dump(exclude_unset=True)


@runtime_checkable
class RuntimeConfigProvider(Protocol):
    """Minimal async read contract for resolving active runtime configuration."""

    async def get_config(self) -> RuntimeConfig: ...

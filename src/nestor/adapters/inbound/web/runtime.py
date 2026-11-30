"""Runtime orchestrator factory and local demo pipeline adapters for the web server."""

import asyncio
import logging
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from pydantic import BaseModel

from nestor.adapters.inbound.web.broadcaster import EventBroadcaster
from nestor.adapters.inbound.web.schemas import CourseItem
from nestor.adapters.inbound.web.settings import PipelineMode, WebServerSettings
from nestor.adapters.outbound.compiler.fake import FakeTexCompiler
from nestor.adapters.outbound.compiler.tectonic import TectonicCompiler
from nestor.adapters.outbound.ffmpeg.fake import FakeAudioProcessor
from nestor.adapters.outbound.ffmpeg.fake_video import FakeVideoProcessor
from nestor.adapters.outbound.llm.fake_multimodal import FakeMultimodalBatchExtractor
from nestor.adapters.outbound.llm.openrouter import OpenRouterClient
from nestor.core.config.compiler import TectonicConfig
from nestor.core.config.llm import OpenRouterConfig
from nestor.core.config.runtime import RuntimeConfigProvider
from nestor.domain.contracts.dtc import (
    CourseMetadata,
    DTCBlock,
    DTCBlockMetadata,
    TimeRange,
)
from nestor.pipeline.conspect.nodes.drafting import build_canonical_preamble
from nestor.pipeline.conspect.state import CritiqueIssue, CritiqueReport, CritiqueSeverity
from nestor.pipeline.orchestrator import HitlPolicy, PipelineOrchestrator
from nestor.pipeline.preprocessing import LecturePreprocessor
from nestor.pipeline.session import SessionStore
from nestor.ports.audio import AudioProcessingResult
from nestor.ports.compiler import CompilationResult, LatexError, LatexErrorKind, TexCompiler
from nestor.ports.llm import LlmResponse
from nestor.ports.video import VideoProcessingResult

DEFAULT_COURSES: tuple[CourseItem, ...] = (
    CourseItem(id="math-analysis", name="Mathematical Analysis"),
    CourseItem(id="linear-algebra", name="Linear Algebra"),
    CourseItem(id="discrete-math", name="Discrete Math"),
)

_COURSE_NAME_BY_ID: dict[str, str] = {course.id: course.name for course in DEFAULT_COURSES}
logger = logging.getLogger(__name__)


def resolve_course_name(course_id: str) -> str:
    """Resolve human-readable course title from a canonical course ID."""
    return _COURSE_NAME_BY_ID.get(
        course_id,
        course_id.replace("-", " ").replace("_", " ").strip().title() or "General Lecture",
    )


class _DelayedAudioProcessor(FakeAudioProcessor):
    def __init__(self, delay_seconds: float) -> None:
        super().__init__(default_segment_count=1, default_segment_duration=120.0)
        self._delay_seconds = delay_seconds

    async def process_lecture_audio(
        self,
        video_path: Path,
        output_dir: Path,
        *,
        segment_duration: float = 300.0,
        timeout: float | None = None,
    ) -> AudioProcessingResult:
        if self._delay_seconds > 0:
            await asyncio.sleep(self._delay_seconds)
        return await super().process_lecture_audio(
            video_path,
            output_dir,
            segment_duration=segment_duration,
            timeout=timeout,
        )


class _DelayedVideoProcessor(FakeVideoProcessor):
    def __init__(self, delay_seconds: float) -> None:
        super().__init__(default_batch_count=1, default_frames_per_batch=4)
        self._delay_seconds = delay_seconds

    async def extract_frames(
        self,
        video_path: Path,
        output_dir: Path,
        *,
        fps: float = 0.5,
        batch_duration: float = 300.0,
        timeout: float | None = None,
    ) -> VideoProcessingResult:
        if self._delay_seconds > 0:
            await asyncio.sleep(self._delay_seconds)
        return await super().extract_frames(
            video_path,
            output_dir,
            fps=fps,
            batch_duration=batch_duration,
            timeout=timeout,
        )


class _DemoMultimodalExtractor(FakeMultimodalBatchExtractor):
    def __init__(self, delay_seconds: float) -> None:
        super().__init__()
        self._delay_seconds = delay_seconds

    async def extract_batch(
        self,
        audio_path: Path | None = None,
        frame_paths: Sequence[Path] = (),
        *,
        time_range: TimeRange | None = None,
        start_index: int = 0,
        batch_index: int = 0,
        model: str | None = None,
    ) -> list[DTCBlock]:
        if self._delay_seconds > 0:
            await asyncio.sleep(self._delay_seconds)
        effective_range = time_range or TimeRange(
            start=float(batch_index * 300),
            end=float((batch_index + 1) * 300),
        )
        midpoint = round(effective_range.start + (effective_range.duration / 2), 3)
        return [
            DTCBlock(
                index=start_index,
                time_range=TimeRange(start=effective_range.start, end=midpoint),
                board_content=r"\int_0^\infty e^{-x^2}\,dx = \frac{\sqrt{\pi}}{2}",
                lector_speech="Evaluate the Gaussian integral by squaring and switching to polar coordinates.",
                metadata=DTCBlockMetadata(
                    confidence=0.96,
                    frame_snapshot_path=None,
                    has_formula=True,
                ),
            ),
            DTCBlock(
                index=start_index + 1,
                time_range=TimeRange(start=midpoint, end=effective_range.end),
                board_content=r"K \subseteq \bigcup_{i=1}^{n} U_{\alpha_i}",
                lector_speech="Every open cover admits a finite subcover; verify the upper index on the board.",
                metadata=DTCBlockMetadata(
                    confidence=0.62,
                    frame_snapshot_path=None,
                    has_formula=True,
                ),
            ),
        ]


class _DemoDraftingLlmClient:
    def __init__(self, delay_seconds: float) -> None:
        self._delay_seconds = delay_seconds

    async def generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LlmResponse[str]:
        if self._delay_seconds > 0:
            await asyncio.sleep(self._delay_seconds)

        inject_compile_error = (
            "compile error" in prompt.lower() or "compile-error" in prompt.lower()
        )
        preamble = build_canonical_preamble(
            CourseMetadata(
                course_id="DEMO-101",
                course_title="Lecture Notes",
                lecture_title="Demo Lecture",
                language="en",
            )
        )
        broken_line = "\n\\undefinednestormacro\n" if inject_compile_error else "\n"
        tex = (
            f"{preamble}\n\n"
            "\\begin{document}\n"
            "\\maketitle\n\n"
            "\\section{Gaussian Integral \\& Compactness}\n"
            "\\begin{theorem}[Gaussian Integral]\n"
            "The improper integral satisfies\n"
            "\\[ \\int_0^\\infty e^{-x^2}\\,dx = \\frac{\\sqrt{\\pi}}{2}. \\]\n"
            "\\end{theorem}\n"
            "\\begin{definition}[Finite Subcover]\n"
            "A subset $K \\subseteq X$ is compact if every open cover $\\{U_\\alpha\\}_{\\alpha \\in A}$ "
            "admits a finite subcover $K \\subseteq \\bigcup_{i=1}^{n} U_{\\alpha_i}$.\n"
            "\\end{definition}"
            f"{broken_line}"
            "\\end{document}\n"
        )
        return LlmResponse[str](
            content=tex,
            parsed=None,
            model=model or "nestor-demo-drafting",
            finish_reason="stop",
        )

    async def generate_structured[T: BaseModel](
        self,
        prompt: str,
        response_model: type[T],
        *,
        system_instruction: str | None = None,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LlmResponse[T]:
        msg = "Demo drafting client does not support structured output."
        raise NotImplementedError(msg)


class _DemoCriticLlmClient:
    def __init__(self, delay_seconds: float) -> None:
        self._delay_seconds = delay_seconds

    async def generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LlmResponse[str]:
        msg = "Demo critic client only supports structured output."
        raise NotImplementedError(msg)

    async def generate_structured[T: BaseModel](
        self,
        prompt: str,
        response_model: type[T],
        *,
        system_instruction: str | None = None,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LlmResponse[T]:
        if self._delay_seconds > 0:
            await asyncio.sleep(self._delay_seconds)
        report = CritiqueReport(
            accepted=True,
            summary="Mathematical derivations verified; 1 low-confidence DTC block flagged for HITL inspection.",
            issues=[
                CritiqueIssue(
                    block_index=1,
                    line=26,
                    end_line=26,
                    excerpt=r"K \subseteq \bigcup_{i=1}^{n} U_{\alpha_i}",
                    severity=CritiqueSeverity.WARNING,
                    category="formula",
                    description="Upper subcover index 'n' had 0.62 extraction confidence; confirm against board.",
                    suggestion="Keep finite index n if consistent with blackboard notation.",
                )
            ],
        )
        parsed = response_model.model_validate(report.model_dump())
        return LlmResponse[T](
            content=parsed.model_dump_json(),
            parsed=parsed,
            model=model or "nestor-demo-critic",
            finish_reason="stop",
        )


class _DemoPatcherLlmClient:
    def __init__(self, delay_seconds: float) -> None:
        self._delay_seconds = delay_seconds

    async def generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LlmResponse[str]:
        if self._delay_seconds > 0:
            await asyncio.sleep(self._delay_seconds)
        preamble = build_canonical_preamble(
            CourseMetadata(
                course_id="DEMO-101",
                course_title="Lecture Notes",
                lecture_title="Demo Lecture",
                language="en",
            )
        )
        # Preserve \undefinednestormacro when testing deliberate compile failure paths.
        marker = "\n\\undefinednestormacro\n" if "\\undefinednestormacro" in prompt else "\n"
        tex = (
            f"{preamble}\n\n"
            "\\begin{document}\n"
            "\\maketitle\n\n"
            "\\section{Gaussian Integral \\& Compactness}\n"
            "\\begin{theorem}[Gaussian Integral]\n"
            "\\[ \\int_0^\\infty e^{-x^2}\\,dx = \\frac{\\sqrt{\\pi}}{2}. \\]\n"
            "\\end{theorem}"
            f"{marker}"
            "\\end{document}\n"
        )
        return LlmResponse[str](
            content=tex,
            parsed=None,
            model=model or "nestor-demo-patcher",
            finish_reason="stop",
        )

    async def generate_structured[T: BaseModel](
        self,
        prompt: str,
        response_model: type[T],
        *,
        system_instruction: str | None = None,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LlmResponse[T]:
        msg = "Demo patcher client does not support structured output."
        raise NotImplementedError(msg)


class _DemoTexCompiler(FakeTexCompiler):
    """Fake compiler that still surfaces realistic diagnostics for deliberate error markers."""

    def __init__(self, delay_seconds: float) -> None:
        super().__init__()
        self._delay_seconds = delay_seconds

    async def compile(
        self,
        source: str,
        *,
        output_filename: str = "document.pdf",
        assets: dict[str, bytes] | None = None,
        timeout: float | None = None,
    ) -> CompilationResult:
        if self._delay_seconds > 0:
            await asyncio.sleep(self._delay_seconds)
        if "\\undefinednestormacro" in source:
            lines = source.splitlines()
            line_num = next(
                (
                    idx
                    for idx, line in enumerate(lines, start=1)
                    if "\\undefinednestormacro" in line
                ),
                1,
            )
            return CompilationResult(
                success=False,
                pdf_bytes=None,
                errors=[
                    LatexError(
                        message="Undefined control sequence.",
                        line=line_num,
                        kind=LatexErrorKind.UNDEFINED_CONTROL_SEQUENCE,
                        context=r"\undefinednestormacro",
                    )
                ],
                log=f"! Undefined control sequence.\nl.{line_num} \\undefinednestormacro\n",
                output_filename=output_filename,
            )
        return await super().compile(
            source,
            output_filename=output_filename,
            assets=assets,
            timeout=timeout,
        )


def build_hitl_policy_from_settings(settings: WebServerSettings) -> HitlPolicy:
    """Build default ``HitlPolicy`` from web server settings."""
    return HitlPolicy(
        pause_after_preprocessing=settings.hitl_pause_after_preprocessing,
        pause_before_compile_on_ambiguous_math=settings.hitl_pause_before_compile_on_ambiguous_math,
        pause_before_completion=settings.hitl_pause_before_completion,
    )


def _resolve_demo_compiler(settings: WebServerSettings) -> TexCompiler:
    if settings.use_real_tectonic:
        config = TectonicConfig.from_env()
        if shutil.which(config.binary_path) or Path(config.binary_path).is_file():
            return TectonicCompiler(config=config)
        logger.warning(
            "Tectonic compiler binary '%s' is unavailable; falling back to _DemoTexCompiler.",
            config.binary_path,
        )
    return _DemoTexCompiler(settings.demo_stage_delay_seconds)


def resolve_compiler_mode(orchestrator: PipelineOrchestrator) -> str:
    """Return a diagnostic label describing the active TeX compiler mode."""
    compiler = orchestrator.tex_compiler
    if isinstance(compiler, TectonicCompiler):
        return "tectonic"
    if isinstance(compiler, FakeTexCompiler):
        return "demo_stub"
    if compiler is None:
        return "stub"
    return "custom"


class _LazyOpenRouterLlmClient:
    """Deferred OpenRouterClient proxy allowing app startup before API key configuration."""

    def __init__(self, config: OpenRouterConfig | None = None) -> None:
        self._config = config
        self._client: OpenRouterClient | None = None
        self._cached_api_key: str | None = None

    def _get_client(self) -> OpenRouterClient:
        config = self._config or OpenRouterConfig()
        current_key = config.raw_api_key
        if self._client is None or current_key != self._cached_api_key:
            self._client = OpenRouterClient(config=config)
            self._cached_api_key = current_key
        return self._client

    async def generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LlmResponse[str]:
        return await self._get_client().generate(
            prompt,
            system_instruction=system_instruction,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    async def generate_structured[T: BaseModel](
        self,
        prompt: str,
        response_model: type[T],
        *,
        system_instruction: str | None = None,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> LlmResponse[T]:
        return await self._get_client().generate_structured(
            prompt,
            response_model,
            system_instruction=system_instruction,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )


def build_orchestrator_for_settings(
    settings: WebServerSettings,
    broadcaster: EventBroadcaster,
    *,
    session_manager: SessionStore | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    runtime_config_store: RuntimeConfigProvider | None = None,
) -> PipelineOrchestrator:
    """Construct the ``PipelineOrchestrator`` configured for production or offline demo mode."""
    policy = build_hitl_policy_from_settings(settings)
    if settings.pipeline_mode == PipelineMode.PRODUCTION:
        production_llm = _LazyOpenRouterLlmClient()
        return PipelineOrchestrator(
            session_manager=session_manager,
            llm_client=production_llm,
            critic_llm_client=production_llm,
            patcher_llm_client=production_llm,
            tex_compiler=TectonicCompiler(config=TectonicConfig.from_env()),
            checkpointer=checkpointer,
            default_hitl_policy=policy,
            event_observer=broadcaster,
            runtime_config_store=runtime_config_store,
        )

    delay = settings.demo_stage_delay_seconds
    preprocessor = LecturePreprocessor(
        audio_processor=_DelayedAudioProcessor(delay),
        video_processor=_DelayedVideoProcessor(delay),
        multimodal_extractor=_DemoMultimodalExtractor(delay),
    )
    return PipelineOrchestrator(
        session_manager=session_manager,
        preprocessor=preprocessor,
        llm_client=_DemoDraftingLlmClient(delay),
        critic_llm_client=_DemoCriticLlmClient(delay),
        patcher_llm_client=_DemoPatcherLlmClient(delay),
        tex_compiler=_resolve_demo_compiler(settings),
        checkpointer=checkpointer,
        default_hitl_policy=policy,
        event_observer=broadcaster,
        runtime_config_store=runtime_config_store,
    )

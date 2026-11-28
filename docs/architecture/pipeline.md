# Nestor Pipeline Architecture

Nestor processes university STEM lectures through two decoupled contours connected by a strict canonical contract:

1. **Preprocessing Contour** (`src/nestor/pipeline/preprocessing.py`) ingests raw lecture video, runs local FFmpeg audio/frame extraction alongside multimodal LLM alignment, and emits a validated `LectureDTC` payload.
2. **Conspect Generation Contour** (`src/nestor/pipeline/conspect/graph.py`) executes a stateful LangGraph multi-agent workflow that converts `LectureDTC` into verified, Tectonic-compilable LaTeX and a compiled PDF.

Separating media ingestion from symbolic verification keeps expensive multimodal transcription out of iterative LaTeX revision loops and provides a deterministic JSON boundary (`LectureDTC`) for offline testing and checkpoint recovery.

---

## End-to-End Data Flow

```mermaid
flowchart TD
    V["Lecture Video (.mp4)"] --> PRE["LecturePreprocessor<br/>(Audio + Frame Sampling + Multimodal LLM)"]
    PRE --> DTC["LectureDTC Contract<br/>(CourseMetadata + Chronological DTCBlocks)"]

    DTC --> START(["START"])
    START --> DRAFT["drafting<br/>(create_drafting_node)"]
    DRAFT --> CRITIC["critic<br/>(create_critic_node)"]

    CRITIC -->|"should_continue_drafting()<br/>rejected & draft_attempts < max_draft_attempts"| DRAFT
    CRITIC -->|"should_continue_drafting()<br/>accepted OR draft_attempts >= max_draft_attempts"| COMP["compiler<br/>(compile_tex_node)"]

    COMP -->|"route_after_compiler()<br/>success OR patch_attempts >= max_patch_attempts"| END_NODE(["END"])
    COMP -->|"route_after_compiler()<br/>failed & patch_attempts < max_patch_attempts"| PATCH["patching<br/>(create_patching_node)"]
    PATCH --> COMP
```

---

## Contour 1: Preprocessing (`LectureDTC` Assembly)

Implemented in `LecturePreprocessor.process` and the `process_lecture` facade (`src/nestor/pipeline/preprocessing.py`):

- **Parallel Media Extraction:** Runs `AudioProcessor.process_lecture_audio` and `VideoProcessor.extract_frames` concurrently via `asyncio.gather` inside an isolated ephemeral working directory (`tempfile.TemporaryDirectory`) that is removed in a `finally` block regardless of success or failure.
- **Sequential Window Alignment:** Iterates across 5-minute windows (`batch_duration = 300.0` by default) and calls `MultimodalBatchExtractor.extract_batch` sequentially so block indices stay contiguous across windows.
- **Monotonicity Clamping:** Clamps jittered timestamps returned by multimodal extraction (`clamped_start >= last_block_start`, `clamped_end >= clamped_start + 0.1`) before instantiating `LectureDTC`.
- **Canonical Output (`src/nestor/domain/contracts/dtc.py`):** `LectureDTC` enforces strict Pydantic v2 invariants (`extra="forbid"`, `frozen=True`), contiguous 0-based `DTCBlock.index` values, non-decreasing `TimeRange.start`, and non-empty `board_content` or `lector_speech`.

---

## Contour 2: Conspect Generation Graph

The conspect contour is constructed by `build_conspect_graph` (`src/nestor/pipeline/conspect/graph.py`) on top of LangGraph `StateGraph(ConspectState)`.

### State Schema & Checkpointing (`src/nestor/pipeline/conspect/state.py`)

`ConspectState` tracks both current artifacts and append-only audit trails:

| Field | Type | Purpose |
| :--- | :--- | :--- |
| `lecture` | `LectureDTC` | Immutable ground-truth lecture payload |
| `status` | `ConspectStatus` | Lifecycle stage (`pending`, `drafting`, `critiquing`, `compiling`, `patching`, `completed`, `failed`) |
| `draft_tex` | `str` | Latest normalized LaTeX source document |
| `critique` | `CritiqueReport \| None` | Latest Critic decision and structured `CritiqueIssue` list |
| `critique_history` | `Annotated[list[CritiqueReport], operator.add]` | Append-only record of all critique rounds |
| `compilation_result` | `CompilationResult \| None` | Latest compiler output (`success`, `pdf_bytes`, `errors`, `log`) |
| `pdf_bytes` | `bytes \| None` | Compiled PDF binary upon success; `None` on failure |
| `compiler_errors` | `list[LatexError]` | Parsed diagnostics passed to Patching |
| `draft_attempts` / `max_draft_attempts` | `int` | Drafting iteration counter and guard (default `3`) |
| `patch_attempts` / `max_patch_attempts` | `int` | Patching iteration counter and guard (default `3`) |
| `human_notes` | `str \| None` | Latest reviewer notes injected during HITL review |
| `human_overrides` | `Annotated[list[HumanOverrideRecord], operator.add]` | Append-only audit trail of manual overrides injected at checkpoints |
| `error_message` | `str \| None` | Terminal diagnostic when compilation fails after budget exhaustion |
| `execution_trace` | `Annotated[list[str], operator.add]` | Ordered node execution trace for observability and testing |

For local development and deterministic testing, `create_memory_checkpointer()` configures LangGraph `MemorySaver` with `JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_ALLOWED_TYPES)` so all Nestor Pydantic models and `StrEnum` types serialize safely even under strict msgpack policies.

### Node Responsibilities

1. **Drafting (`create_drafting_node` in `src/nestor/pipeline/conspect/nodes/drafting.py`)**
   - Injects `CourseMetadata`, a deterministic Tectonic/XeTeX canonical preamble (`build_canonical_preamble` using `fontspec`, `polyglossia`, `amsmath`, `amssymb`, `amsthm`, `mathtools`, `geometry`, `hyperref`), and serialized DTC blocks.
   - Marks blocks with `confidence < 0.75` (`LOW_CONFIDENCE_THRESHOLD`) as `LOW CONFIDENCE` so the model avoids guessing unreadable blackboard details.
   - On revision passes (`critique.accepted == False`), injects the active `CritiqueReport` (line numbers, excerpts, descriptions, suggestions), `prior_critiques` summary to avoid regressions, and the previous draft.
   - `normalize_generated_latex` strips accidental Markdown code fences and ensures a valid `\documentclass ... \end{document}` envelope.

2. **Critic (`create_critic_node` in `src/nestor/pipeline/conspect/nodes/critic.py`)**
   - Uses `LlmClient.generate_structured(..., CritiqueReport)` at `temperature=0.0` against ground-truth DTC blocks, prior critique history, and 1-based line-numbered LaTeX (`format_numbered_latex`).
   - Audits formula fidelity, logical rigor, hallucination elimination, and completeness across categories (`formula`, `hallucination`, `logic`, `proof`, `hypothesis`, `omission`, `notation`, `terminology`).
   - `normalize_critique_report` enforces deterministic safety invariants: out-of-bounds `line` / `end_line` numbers are cleared or clamped against actual line count, and any `CritiqueSeverity.ERROR` issue forces `accepted=False` even if the LLM emitted `accepted=True`. Advisory `WARNING` issues do not block acceptance.

3. **Compiler (`compile_tex_node` / `create_compile_tex_node` in `src/nestor/pipeline/conspect/graph.py`)**
   - Invokes `TexCompiler.compile(draft_tex)` (`TectonicCompiler` in production, `FakeTexCompiler` in tests, or an in-memory stub if `tex_compiler=None`).
   - Sets `ConspectStatus.COMPLETED` and populates `pdf_bytes` on success.
   - On failure within `patch_attempts < max_patch_attempts`, sets `ConspectStatus.COMPILING` and exposes structured `compiler_errors` (`LatexError`) plus raw `compilation_result.log` for the Patching node.
   - On failure once `patch_attempts >= max_patch_attempts` (or `max_patch_attempts <= 0`), marks `ConspectStatus.FAILED` with `pdf_bytes=None` and an explicit `error_message`.

4. **Patching (`create_patching_node` in `src/nestor/pipeline/conspect/nodes/patcher.py`)**
   - Operates as a surgical LaTeX build-repair engineer (`temperature=0.0`), constrained to fix syntax, delimiters, undefined macros, escaping, or legacy `pdflatex` packages (`inputenc`/`fontenc`) without altering verified mathematics.
   - Feeds `format_compiler_diagnostics` (structured `LatexError` items plus the tail of the raw TeX log capped at `MAX_COMPILER_LOG_CHARS = 8000` so final fatal traces are preserved) alongside the line-numbered failing `.tex` source.

---

## Routing, Trade-offs, and Failure Modes

### Conditional Routing Choices

- **Best-Effort Exit from Critic Loop (`should_continue_drafting`):**
  When `critique.accepted` is `False` and `draft_attempts >= max_draft_attempts`, the graph proceeds to `compiler` instead of terminating as `FAILED`.
  *Trade-off:* A lecture with minor unresolved proof gaps or unverified low-confidence fragments still compiles into a reviewable PDF for Human-in-the-Loop inspection rather than discarding the entire run.
- **Hard Failure Gate on Compiler Loop (`route_after_compiler`):**
  When `compilation_result.success` is `False` and `patch_attempts >= max_patch_attempts`, the graph terminates at `END` with `status=ConspectStatus.FAILED` and `pdf_bytes=None`.
  *Trade-off:* Uncompilable LaTeX must never silently emit a partial or corrupt PDF artifact.

### Failure Modes & Error Boundaries

- **LLM / Schema Failures:** Transient provider errors (`LlmProviderError`, `LlmRateLimitError`, `LlmTimeoutError`), unparseable Critic payloads (`CriticError`), or empty completions (`DraftingError`, `PatchingError`) propagate loudly instead of triggering hidden retries inside graph edges.
- **Compiler Infrastructure Failures:** Missing compiler binary (`TexNotFoundError`), timeouts (`TexTimeoutError`), or insecure asset path traversal (`TexCompilerError`) propagate immediately rather than wasting Patching LLM calls on non-LaTeX errors.
- **Log Truncation Risk:** Long TeX logs are truncated from the head (`MAX_COMPILER_LOG_CHARS = 8000`) in `format_compiler_diagnostics`; structured `LatexError` objects extracted by `parse_latex_log` (`src/nestor/adapters/outbound/compiler/log_parser.py`) act as the primary anchor if the raw log is noisy.

---

## Ports & Adapters Isolation (Offline Verification)

All external dependencies and delivery channels sit outside the core contours:

### Outbound Adapters (`src/nestor/ports/` -> `src/nestor/adapters/outbound/`)

| Contour | Port (`src/nestor/ports/`) | Production Adapter (`src/nestor/adapters/outbound/`) | Deterministic Test Adapter |
| :--- | :--- | :--- | :--- |
| LLM Agents | `LlmClient` | `OpenRouterLlmClient`, `GeminiLlmClient` | `FakeLlmClient` |
| LaTeX Engine | `TexCompiler` | `TectonicCompiler` (`--untrusted` sandbox) | `FakeTexCompiler` |
| Audio / Video | `AudioProcessor`, `VideoProcessor` | `FFmpegAudioProcessor`, `FFmpegVideoProcessor` | `FakeAudioProcessor`, `FakeVideoProcessor` |
| Multimodal OCR | `MultimodalBatchExtractor` | `GeminiMultimodalBatchExtractor` | `FakeMultimodalBatchExtractor` |

### Optional Inbound Delivery Adapters (`src/nestor/adapters/inbound/`)

The core pipeline (`nestor.domain`, `nestor.ports`, `nestor.pipeline`, `nestor.core`) has **zero** runtime or import dependencies on any web framework. Inbound channels act strictly as optional driving adapters:

- **Web HTTP & WebSocket Adapter (`src/nestor/adapters/inbound/web/`):** Optional FastAPI delivery layer packaged under `[project.optional-dependencies].web` (`pip install nestor[web]`). Provides `create_app`, `NESTOR_WEB_*` `pydantic-settings` configuration, structured `request_id` logging, `CORS` + `RequestIdMiddleware`, `/health` probe, `/sessions` + `/sessions/{session_id}` + `POST /sessions/{session_id}/overrides` HITL inspection and state-injection endpoints, and the `/ws/sessions/{session_id}` WebSocket stream (`EventBroadcaster` implementing `PipelineEventObserver` to translate LangGraph `astream(stream_mode="updates")` node updates, compiler logs, and live `draft_tex` snapshots). See [ADR-001](../decisions/001-optional-web-adapter.md).
- **CLI Adapter (`src/nestor/adapters/inbound/cli/`):** Headless command-line entrypoint for local and batch runs without HTTP dependencies.

Because `build_conspect_graph` accepts per-role `LlmClient` ports (`llm_client`, `critic_llm_client`, `patcher_llm_client`) and `tex_compiler`, `tests/e2e/test_conspect_pipeline.py` exercises the real prompt builders, output normalizers, Pydantic validation, LangGraph routing functions, and `MemorySaver` checkpointer completely offline across green-path, Critic rejection, compiler recovery, combined recovery, and budget-exhaustion scenarios.

---

## Async Orchestration & Session Lifecycle

To bridge both contours without leaking HTTP transport concerns into core logic, `PipelineOrchestrator` (`src/nestor/pipeline/orchestrator.py`) and `SessionManager` (`src/nestor/pipeline/session.py`) manage asynchronous full-pipeline dispatch, concurrency limits, and task session state transitions:

```mermaid
stateDiagram-v2
    [*] --> PENDING : create_session / dispatch
    PENDING --> PREPROCESSING : start preprocessing
    PENDING --> AGENT_LOOP : dispatch_from_lecture
    PENDING --> FAILED : cancelled while queued

    PREPROCESSING --> AGENT_LOOP : DTC assembled
    PREPROCESSING --> HITL_PAUSE : pause_after_preprocessing
    PREPROCESSING --> FAILED : media or OCR error

    AGENT_LOOP --> HITL_PAUSE : interrupt or HitlPolicy match
    AGENT_LOOP --> COMPLETED : PDF compiled
    AGENT_LOOP --> FAILED : budget exhausted or runtime error

    HITL_PAUSE --> AGENT_LOOP : resume with edits or graph resume
    HITL_PAUSE --> COMPLETED : human approval
    HITL_PAUSE --> FAILED : human rejection or cancel

    COMPLETED --> [*]
    FAILED --> [*]
```

- **Coroutine-Safe Session State (`SessionManager`):** Stores immutable `TaskSession` snapshots protected by an `asyncio.Lock`, validates every transition against `VALID_SESSION_TRANSITIONS`, and records an append-only `state_history` (`SessionStateEvent`).
- **Non-Blocking Dispatch (`PipelineOrchestrator.dispatch`):** Registers a `PENDING` session, launches background `asyncio.Task` execution gated by an optional `max_concurrent_tasks` semaphore, and exposes `wait_for_session` (using `asyncio.shield`), `pause_session`, `resume_session`, `cancel_session`, and `shutdown`.
- **Configurable HITL Checkpoints (`HitlPolicy` & LangGraph Interrupts):** Supports compile-time and per-policy `interrupt_before` / `interrupt_after` points (including `pause_before_compile_on_ambiguous_math` for low-confidence math blocks), post-preprocessing/post-loop review triggers, checkpoint inspection via `get_checkpoint_inspection` (`AmbiguousMathSection`), and graph resumption with validated state injection (`aupdate_state` for `draft_tex`, `DTCBlockOverride`, `critique` overrides with `as_node` re-routing, and `HumanOverrideRecord` audit logging).

---

## Non-Goals (Current Scope)

- Persistent database checkpointers (e.g., `PostgresSaver`), persistent session repositories, and distributed background job queues are deferred to the application server integration phase.
- Multi-lecture textbook merging remains outside the single-lecture orchestration MVP.

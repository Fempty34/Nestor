import type {
  AgentActivityEntry,
  AgentStateEventDto,
  AmbiguousMathSectionDto,
  CompilerLogEventDto,
  ConspectStatus,
  Course,
  CritiqueReportDto,
  DraftLatexSnapshotEventDto,
  HitlSubmissionInput,
  HumanOverrideRecordDto,
  LectureJob,
  LectureStatus,
  PipelineStep,
  PipelineStepId,
  PipelineStepStatus,
  SessionDetailResponseDto,
  SessionOverrideRequestDto,
  SessionStatus,
  SessionStatusEventDto,
  StreamEventDto,
  UploadLecturePayload,
} from '@/types/lecture'
import type {
  AdminConfigResponse,
  AdminLogEntry,
  AdminLogStreamEvent,
  AdminLogsQuery,
  AdminLogsResponse,
  AdminStatsResponse,
  RuntimeConfig,
  RuntimeConfigUpdate,
} from '@/types/admin'

export const API_BASE_URL = (process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000/api/v1').replace(/\/+$/, '')
export const USE_MOCK_DATA = process.env.NEXT_PUBLIC_USE_MOCKS === 'true'

export interface UploadLectureResponse { job: LectureJob }
export interface LecturesResponse { lectures: LectureJob[] }
export interface CoursesResponse { courses: Course[] }

export const TERMINAL_LECTURE_STATUSES: ReadonlySet<LectureStatus> = new Set(['completed', 'failed'])

export const NESTOR_STEP_DEFINITIONS: ReadonlyArray<{ id: Exclude<PipelineStepId, 'hitl_pause'>; label: string }> = [
  { id: 'preprocessing', label: 'Preprocessing' },
  { id: 'drafting', label: 'Drafting' },
  { id: 'critic', label: 'Critic' },
  { id: 'compiling', label: 'Compiling' },
  { id: 'patching', label: 'Patching' },
]

const STAGE_WEIGHTS: Record<Exclude<PipelineStepId, 'hitl_pause'>, number> = {
  preprocessing: 25,
  drafting: 25,
  critic: 20,
  compiling: 20,
  patching: 10,
}

const MAX_ACTIVITY_LOG_ENTRIES = 200

const DEFAULT_COURSES: Course[] = [
  { id: 'math-analysis', name: 'Mathematical Analysis' },
  { id: 'linear-algebra', name: 'Linear Algebra' },
  { id: 'discrete-math', name: 'Discrete Math' },
]

export function normalizeNodeToStepId(node: string | null | undefined): PipelineStepId | null {
  if (!node) return null
  switch (node.toLowerCase()) {
    case 'preprocessing':
      return 'preprocessing'
    case 'drafting':
      return 'drafting'
    case 'critic':
    case 'critiquing':
      return 'critic'
    case 'compiler':
    case 'compiling':
    case 'hitl_compile':
      return 'compiling'
    case 'patching':
      return 'patching'
    case 'hitl_pause':
      return 'hitl_pause'
    default:
      return null
  }
}

export function resolveLectureStatus(
  sessionStatus: SessionStatus,
  conspectStatus: ConspectStatus | null | undefined,
): LectureStatus {
  switch (sessionStatus) {
    case 'completed':
      return 'completed'
    case 'failed':
      return 'failed'
    case 'hitl_pause':
      return 'hitl_pause'
    case 'preprocessing':
      return 'preprocessing'
    case 'pending':
      return 'pending'
    case 'agent_loop':
      switch (conspectStatus) {
        case 'drafting':
          return 'drafting'
        case 'critiquing':
          return 'critic'
        case 'compiling':
          return 'compiling'
        case 'patching':
          return 'patching'
        case 'completed':
          return 'compiling'
        case 'failed':
          return 'failed'
        default:
          return 'drafting'
      }
  }
}

function resolvePausedStepId(
  pendingNodes: string[],
  conspectStatus: ConspectStatus | null | undefined,
  executionTrace: string[],
): Exclude<PipelineStepId, 'hitl_pause'> {
  const fromPending = normalizeNodeToStepId(pendingNodes[0])
  if (fromPending && fromPending !== 'hitl_pause') return fromPending

  const fromConspect = normalizeNodeToStepId(conspectStatus)
  if (fromConspect && fromConspect !== 'hitl_pause') return fromConspect

  const lastTrace = normalizeNodeToStepId(executionTrace[executionTrace.length - 1])
  if (lastTrace && lastTrace !== 'hitl_pause') return lastTrace

  return executionTrace.length === 0 ? 'preprocessing' : 'compiling'
}

function clampPercent(value: number): number {
  return Math.max(0, Math.min(100, Math.round(value)))
}

export function buildPipelineSteps(params: {
  status: LectureStatus
  conspectStatus?: ConspectStatus | null
  executionTrace?: string[]
  pendingNodes?: string[]
  previousSteps?: PipelineStep[]
  activeStepProgress?: number | null
  activeStepDetail?: string | null
  completedNodeId?: Exclude<PipelineStepId, 'hitl_pause'> | null
  completedNodeDetail?: string | null
}): PipelineStep[] {
  const {
    status,
    conspectStatus = null,
    executionTrace = [],
    pendingNodes = [],
    previousSteps = [],
    activeStepProgress = null,
    activeStepDetail,
    completedNodeId = null,
    completedNodeDetail,
  } = params
  const visited = new Set(
    executionTrace
      .map((node) => normalizeNodeToStepId(node))
      .filter((id): id is Exclude<PipelineStepId, 'hitl_pause'> => id !== null && id !== 'hitl_pause'),
  )
  const previousMap = new Map(previousSteps.map((step) => [step.id, step]))

  if (status === 'completed') {
    return NESTOR_STEP_DEFINITIONS.map((def) => {
      const prev = previousMap.get(def.id)
      const detail =
        def.id === 'patching' && !visited.has('patching')
          ? 'Clean compile'
          : def.id === completedNodeId && completedNodeDetail
            ? completedNodeDetail
            : prev?.detail
      return {
        id: def.id,
        label: def.label,
        status: 'completed' as PipelineStepStatus,
        progress: 100,
        detail,
      }
    })
  }

  if (status === 'pending') {
    return NESTOR_STEP_DEFINITIONS.map((def) => ({
      id: def.id,
      label: def.label,
      status: 'pending' as PipelineStepStatus,
      progress: 0,
    }))
  }

  const targetStepId: Exclude<PipelineStepId, 'hitl_pause'> =
    status === 'hitl_pause' || status === 'failed'
      ? resolvePausedStepId(pendingNodes, conspectStatus, executionTrace)
      : status

  const targetIndex = Math.max(
    0,
    NESTOR_STEP_DEFINITIONS.findIndex((def) => def.id === targetStepId),
  )

  return NESTOR_STEP_DEFINITIONS.map((def, index) => {
    const prev = previousMap.get(def.id)
    if (index < targetIndex) {
      return {
        id: def.id,
        label: def.label,
        status: 'completed',
        progress: 100,
        detail:
          def.id === completedNodeId && completedNodeDetail !== undefined
            ? completedNodeDetail ?? undefined
            : prev?.status === 'completed'
              ? prev.detail
              : undefined,
      }
    }
    if (index === targetIndex) {
      if (status === 'failed') {
        return {
          id: def.id,
          label: def.label,
          status: 'failed',
          progress: clampPercent(activeStepProgress ?? prev?.progress ?? 0),
          detail: activeStepDetail ?? prev?.detail,
        }
      }
      if (status === 'hitl_pause') {
        return {
          id: def.id,
          label: def.label,
          status: 'hitl_pause',
          progress: clampPercent(activeStepProgress ?? prev?.progress ?? 0),
          detail: activeStepDetail ?? 'Awaiting review',
        }
      }
      const fallbackStart = visited.has(def.id) ? 15 : 5
      const resolvedProgress =
        activeStepProgress !== null && activeStepProgress !== undefined
          ? clampPercent(activeStepProgress)
          : prev?.status === 'processing'
            ? prev.progress
            : fallbackStart
      const resolvedDetail =
        activeStepDetail !== undefined
          ? activeStepDetail ?? undefined
          : prev?.status === 'processing'
            ? prev.detail
            : undefined
      return {
        id: def.id,
        label: def.label,
        status: 'processing',
        progress: resolvedProgress,
        detail: resolvedDetail,
      }
    }
    return {
      id: def.id,
      label: def.label,
      status: 'pending',
      progress: 0,
    }
  })
}

export function computeLectureProgress(status: LectureStatus, steps: PipelineStep[]): number {
  if (status === 'completed') return 100
  if (status === 'pending') return 0
  if (steps.length === 0) return 0

  let total = 0
  for (const step of steps) {
    const weight =
      STAGE_WEIGHTS[step.id as Exclude<PipelineStepId, 'hitl_pause'>] ?? 100 / steps.length
    if (step.status === 'completed') {
      total += weight
    } else if (
      step.status === 'processing' ||
      step.status === 'hitl_pause' ||
      step.status === 'failed'
    ) {
      total += weight * (clampPercent(step.progress) / 100)
    }
  }
  return clampPercent(total)
}

function buildPdfUrl(sessionId: string, hasPdf: boolean, explicitPdfUrl?: string | null): string | null {
  if (!hasPdf) return null
  if (explicitPdfUrl) return explicitPdfUrl
  return `${API_BASE_URL}/sessions/${encodeURIComponent(sessionId)}/pdf`
}

export function mapSessionDetailToLectureJob(
  dto: SessionDetailResponseDto,
  existing?: LectureJob,
): LectureJob {
  const status = resolveLectureStatus(dto.status, dto.conspect_status)
  const steps = buildPipelineSteps({
    status,
    conspectStatus: dto.conspect_status,
    executionTrace: dto.execution_trace,
    pendingNodes: dto.pending_nodes,
    previousSteps: existing?.steps,
  })
  const progress = computeLectureProgress(status, steps)
  const shortId = dto.session_id.slice(0, 8)

  return {
    id: dto.session_id,
    threadId: dto.thread_id,
    title: dto.title?.trim() || existing?.title || `Lecture ${shortId}`,
    courseId: dto.course_id?.trim() || existing?.courseId || DEFAULT_COURSES[0].id,
    sourceName: dto.source_name?.trim() || existing?.sourceName || `${dto.session_id}.mp4`,
    status,
    sessionStatus: dto.status,
    conspectStatus: dto.conspect_status,
    isInterrupted: dto.is_interrupted,
    pendingNodes: dto.pending_nodes,
    hitlReason: dto.hitl_reason,
    draftTex: dto.draft_tex,
    critique: dto.critique,
    ambiguousSections: dto.ambiguous_sections,
    compilerErrors: dto.compiler_errors,
    executionTrace: dto.execution_trace,
    humanNotes: dto.human_notes,
    humanOverrides: dto.human_overrides,
    hasPdf: dto.has_pdf,
    progress,
    createdAt: dto.created_at,
    updatedAt: dto.updated_at,
    startedAt: dto.started_at,
    completedAt: dto.completed_at,
    steps,
    activityLog: existing?.activityLog ?? [],
    error: dto.error_message ?? undefined,
    pdfUrl: buildPdfUrl(dto.session_id, dto.has_pdf, dto.pdf_url),
  }
}

function appendActivityLog(
  current: AgentActivityEntry[],
  entry: Omit<AgentActivityEntry, 'id'>,
): AgentActivityEntry[] {
  const id = `${entry.timestamp}|${entry.kind}|${entry.stage}|${entry.message}`
  if (current.some((item) => item.id === id)) return current
  const next = [...current, { ...entry, id }]
  return next.length > MAX_ACTIVITY_LOG_ENTRIES ? next.slice(-MAX_ACTIVITY_LOG_ENTRIES) : next
}

function formatAgentStateEntry(event: AgentStateEventDto): Omit<AgentActivityEntry, 'id'> {
  const stage = event.node
  if (event.node === 'critic') {
    const accepted = event.critique_accepted
    const issuesCount = event.critique_issues_count ?? 0
    return {
      timestamp: event.timestamp,
      kind: 'agent_state',
      stage,
      severity: accepted === false ? 'warning' : 'success',
      message:
        accepted === false
          ? `Critic requested revision (${issuesCount} issue${issuesCount === 1 ? '' : 's'})`
          : 'Critic approved LaTeX draft',
      detail: event.critique_summary ?? undefined,
    }
  }

  if (event.node === 'drafting') {
    const attemptLabel = event.draft_attempts ? ` (pass #${event.draft_attempts})` : ''
    return {
      timestamp: event.timestamp,
      kind: 'agent_state',
      stage,
      severity: 'info',
      message: `Drafting agent generated LaTeX${attemptLabel}`,
      detail: event.error_message ?? undefined,
    }
  }

  if (event.node === 'patching') {
    const attemptLabel = event.patch_attempts ? ` (attempt #${event.patch_attempts})` : ''
    return {
      timestamp: event.timestamp,
      kind: 'agent_state',
      stage,
      severity: 'warning',
      message: `Patching agent fixed compiler diagnostics${attemptLabel}`,
      detail: event.error_message ?? undefined,
    }
  }

  if (event.node === 'compiler') {
    return {
      timestamp: event.timestamp,
      kind: 'agent_state',
      stage,
      severity: event.error_message ? 'error' : 'info',
      message: event.error_message ? 'Compiler stage reported failure' : 'Compiler node executed',
      detail: event.error_message ?? undefined,
    }
  }

  return {
    timestamp: event.timestamp,
    kind: 'agent_state',
    stage,
    severity: event.error_message ? 'error' : 'info',
    message: `Node ${event.node} updated (${event.conspect_status ?? 'active'})`,
    detail: event.error_message ?? undefined,
  }
}

function isHistoricalReplayEvent(eventTimestamp: string, currentUpdatedAt: string): boolean {
  const eventMs = Date.parse(eventTimestamp)
  const currentMs = Date.parse(currentUpdatedAt)
  return Number.isFinite(eventMs) && Number.isFinite(currentMs) && eventMs < currentMs
}

export function applyStreamEvent(lecture: LectureJob, event: StreamEventDto): LectureJob {
  if (event.type === 'pong') return lecture

  if (event.type === 'session_status') {
    const status = resolveLectureStatus(event.status, event.conspect_status ?? lecture.conspectStatus)
    const entry = {
      timestamp: event.timestamp,
      kind: 'session_status' as const,
      stage: status,
      severity: (status === 'failed'
        ? 'error'
        : status === 'completed'
          ? 'success'
          : status === 'hitl_pause'
            ? 'warning'
            : 'info') as 'info' | 'success' | 'warning' | 'error',
      message: event.reason || `Session entered ${status}`,
      detail: event.hitl_reason || event.error_message || undefined,
    }
    if (isHistoricalReplayEvent(event.timestamp, lecture.updatedAt)) {
      return {
        ...lecture,
        activityLog: appendActivityLog(lecture.activityLog, entry),
      }
    }

    const steps = buildPipelineSteps({
      status,
      conspectStatus: event.conspect_status ?? lecture.conspectStatus,
      executionTrace: event.execution_trace,
      pendingNodes: event.pending_nodes,
      previousSteps: lecture.steps,
    })
    const progress = computeLectureProgress(status, steps)

    const hasPdf = Boolean(event.has_pdf)
    const hasErrors = status === 'failed'
    const shouldClearCompilerErrors =
      status === 'completed' || status === 'preprocessing' || status === 'pending'
    return {
      ...lecture,
      status,
      sessionStatus: event.status,
      conspectStatus: event.conspect_status ?? lecture.conspectStatus,
      isInterrupted: status === 'hitl_pause',
      pendingNodes: event.pending_nodes,
      hitlReason: event.hitl_reason ?? (status === 'hitl_pause' ? lecture.hitlReason : null),
      hasPdf,
      executionTrace: event.execution_trace,
      compilerErrors: shouldClearCompilerErrors ? [] : lecture.compilerErrors,
      progress,
      steps,
      updatedAt: event.timestamp,
      completedAt: status === 'completed' ? (lecture.completedAt ?? event.timestamp) : lecture.completedAt,
      error: hasErrors
        ? event.error_message ?? lecture.error
        : event.error_message ?? undefined,
      pdfUrl: buildPdfUrl(lecture.id, hasPdf, status === 'completed' && hasPdf ? lecture.pdfUrl : null),
      activityLog: appendActivityLog(lecture.activityLog, entry),
    }
  }

  if (event.type === 'stage_progress') {
    if (isHistoricalReplayEvent(event.timestamp, lecture.updatedAt)) {
      return lecture
    }
    const targetStage = normalizeNodeToStepId(event.stage)
    const steps = lecture.steps.map((step) => {
      if (step.id !== targetStage) return step
      return {
        ...step,
        progress: clampPercent(event.step_progress),
        detail: event.detail ?? step.detail,
      }
    })
    return {
      ...lecture,
      steps,
      progress: computeLectureProgress(lecture.status, steps),
      updatedAt: event.timestamp,
    }
  }

  if (event.type === 'agent_state') {
    const activityEntry = formatAgentStateEntry(event)
    if (isHistoricalReplayEvent(event.timestamp, lecture.updatedAt)) {
      return {
        ...lecture,
        activityLog: appendActivityLog(lecture.activityLog, activityEntry),
      }
    }

    const nodeStage = normalizeNodeToStepId(event.node)
    const status =
      TERMINAL_LECTURE_STATUSES.has(lecture.status) || lecture.status === 'hitl_pause'
        ? lecture.status
        : event.conspect_status
          ? resolveLectureStatus('agent_loop', event.conspect_status)
          : nodeStage && nodeStage !== 'hitl_pause'
            ? nodeStage
            : lecture.status
    const executionTrace = event.execution_trace.length > 0 ? event.execution_trace : lecture.executionTrace ?? []
    const completedNodeId =
      nodeStage && nodeStage !== 'hitl_pause' ? nodeStage : null

    let activeStepProgress: number | null = null
    let activeStepDetail: string | null | undefined = undefined
    if (completedNodeId === status) {
      activeStepProgress = event.step_progress ?? null
      activeStepDetail = event.progress_detail
    } else if (status === 'drafting' && event.draft_attempts && event.max_draft_attempts) {
      activeStepProgress = Math.min(
        85,
        Math.round((event.draft_attempts / Math.max(1, event.max_draft_attempts)) * 60),
      )
      activeStepDetail = `Revision ${event.draft_attempts}/${event.max_draft_attempts}`
    } else if (status === 'patching' && event.patch_attempts && event.max_patch_attempts) {
      activeStepProgress = Math.min(
        90,
        Math.round((event.patch_attempts / Math.max(1, event.max_patch_attempts)) * 85),
      )
      activeStepDetail = `Patch ${event.patch_attempts}/${event.max_patch_attempts}`
    }

    const steps = buildPipelineSteps({
      status,
      conspectStatus: event.conspect_status ?? lecture.conspectStatus,
      executionTrace,
      pendingNodes: lecture.pendingNodes,
      previousSteps: lecture.steps,
      activeStepProgress,
      activeStepDetail,
      completedNodeId,
      completedNodeDetail: event.progress_detail,
    })

    return {
      ...lecture,
      status,
      conspectStatus: event.conspect_status ?? lecture.conspectStatus,
      executionTrace,
      steps,
      progress: computeLectureProgress(status, steps),
      updatedAt: event.timestamp,
      error: event.error_message ?? lecture.error,
      activityLog: appendActivityLog(lecture.activityLog, activityEntry),
    }
  }

  if (event.type === 'compiler_log') {
    const firstError = event.errors[0]
    const detail = firstError
      ? `Line ${firstError.line ?? '?'}: ${firstError.message}`
      : event.log.trim() || undefined
    return {
      ...lecture,
      compilerErrors: event.success ? [] : event.errors,
      updatedAt: event.timestamp,
      activityLog: appendActivityLog(lecture.activityLog, {
        timestamp: event.timestamp,
        kind: 'compiler_log',
        stage: event.node,
        severity: event.success ? 'success' : 'error',
        message: event.success
          ? `Compiled ${event.output_filename} cleanly`
          : `Compiler failed (${event.errors.length} diagnostic${event.errors.length === 1 ? '' : 's'})`,
        detail,
      }),
    }
  }

  if (event.type === 'draft_latex_snapshot') {
    const snapshotStage = normalizeNodeToStepId(event.node)
    const steps = lecture.steps.map((step) => {
      if (step.id !== snapshotStage || step.status !== 'processing') return step
      return {
        ...step,
        progress: Math.max(step.progress, 75),
      }
    })
    return {
      ...lecture,
      draftTex: event.draft_tex,
      steps,
      progress: computeLectureProgress(lecture.status, steps),
      updatedAt: event.timestamp,
      activityLog: appendActivityLog(lecture.activityLog, {
        timestamp: event.timestamp,
        kind: 'draft_latex_snapshot',
        stage: event.node,
        severity: 'info',
        message: `LaTeX snapshot updated (${event.line_count} lines)`,
      }),
    }
  }

  return {
    ...lecture,
    updatedAt: event.timestamp,
    activityLog: appendActivityLog(lecture.activityLog, {
      timestamp: event.timestamp,
      kind: 'error',
      stage: 'websocket',
      severity: 'error',
      message: event.detail,
      detail: event.code,
    }),
  }
}

export function getSessionWebSocketUrl(
  sessionId: string,
  options: { replay?: boolean; closeOnComplete?: boolean } = {},
): string {
  const { replay = true, closeOnComplete = true } = options
  const configuredWsBase = process.env.NEXT_PUBLIC_WS_URL?.replace(/\/+$/, '')

  let wsBase: string
  if (configuredWsBase) {
    wsBase = configuredWsBase
  } else {
    try {
      const parsed = new URL(API_BASE_URL)
      const protocol = parsed.protocol === 'https:' ? 'wss:' : 'ws:'
      wsBase = `${protocol}//${parsed.host}`
    } catch {
      const protocol = typeof window !== 'undefined' && window.location.protocol === 'https:' ? 'wss:' : 'ws:'
      const host = typeof window !== 'undefined' ? window.location.host : 'localhost:8000'
      wsBase = `${protocol}//${host}`
    }
  }

  const params = new URLSearchParams({
    replay: String(replay),
    close_on_complete: String(closeOnComplete),
  })
  return `${wsBase}/ws/sessions/${encodeURIComponent(sessionId)}?${params.toString()}`
}

// ---------------------------------------------------------------------------
// Offline mock data & simulated WebSocket stream for standalone frontend mode
// ---------------------------------------------------------------------------

let mockJobs: LectureJob[] = [
  {
    id: 'job-104',
    threadId: 'job-104',
    title: 'Lecture 4: Riemann Theorem',
    courseId: 'math-analysis',
    sourceName: 'lecture-04.mp4',
    status: 'drafting',
    sessionStatus: 'agent_loop',
    conspectStatus: 'drafting',
    progress: 38,
    createdAt: '2026-03-18T12:10:00Z',
    updatedAt: new Date().toISOString(),
    pdfUrl: null,
    executionTrace: ['preprocessing'],
    steps: buildPipelineSteps({ status: 'drafting', executionTrace: ['preprocessing'] }),
    activityLog: [
      {
        id: 'mock-104-1',
        timestamp: '2026-03-18T12:10:02Z',
        kind: 'session_status',
        stage: 'preprocessing',
        severity: 'info',
        message: 'Extracted 18 blackboard keyframes and aligned transcript',
      },
      {
        id: 'mock-104-2',
        timestamp: '2026-03-18T12:10:15Z',
        kind: 'session_status',
        stage: 'drafting',
        severity: 'info',
        message: 'Entered conspect agent loop (drafting)',
      },
    ],
  },
  {
    id: 'job-105',
    threadId: 'job-105',
    title: 'Lecture 5: Topology Basics',
    courseId: 'math-analysis',
    sourceName: 'lecture-05.mkv',
    status: 'hitl_pause',
    sessionStatus: 'hitl_pause',
    conspectStatus: 'critiquing',
    isInterrupted: true,
    pendingNodes: ['compiler'],
    hitlReason: 'Low-confidence formula in block #2 (0.61 < 0.75) before compilation.',
    draftTex: [
      '\\documentclass[11pt,a4paper]{article}',
      '\\usepackage{amsmath,amssymb,amsthm}',
      '\\newtheorem{definition}{Definition}',
      '\\newtheorem{theorem}{Theorem}',
      '\\begin{document}',
      '\\section*{Lecture 5: Metric Spaces \\& Topology Basics}',
      '',
      '\\begin{definition}[Open Ball]',
      'Let $(X, d)$ be a metric space. The open ball of radius $r > 0$ centered at $x_0 \\in X$ is defined as',
      '\\[ B_r(x_0) = \\{ x \\in X : d(x, x_0) < r \\}. \\]',
      '\\end{definition}',
      '',
      '\\begin{theorem}[Hausdorff Separation]',
      'Every metric space $(X, d)$ is Hausdorff: for any distinct points $x \\neq y$ in $X$, setting $r = \\frac{1}{2} d(x, y) > 0$ yields disjoint open balls $B_r(x) \\cap B_r(y) = \\emptyset$.',
      '\\end{theorem}',
      '',
      '\\begin{definition}[Compactness via Open Covers]',
      'A subset $K \\subseteq X$ is compact if every open cover $\\{U_\\alpha\\}_{\\alpha \\in A}$ admits a finite subcover $K \\subseteq \\bigcup_{i=1}^{?} U_{\\alpha_i}$.',
      '\\end{definition}',
      '',
      '\\begin{proof}',
      'Suppose $z \\in B_r(x) \\cap B_r(y)$. By the triangle inequality, $d(x, y) \\le d(x, z) + d(z, y) < r + r = d(x, y)$, contradiction.',
      '\\end{proof}',
      '\\end{document}',
    ].join('\n'),
    critique: {
      accepted: false,
      summary: 'Draft captures metric axioms and Hausdorff proof cleanly, but flagged 1 uncertain finite index bound and 1 omitted compactness hypothesis.',
      issues: [
        {
          block_index: 2,
          line: 18,
          end_line: 18,
          excerpt: 'K \\subseteq \\bigcup_{i=1}^{?} U_{\\alpha_i}',
          severity: 'error',
          category: 'formula',
          description: 'Upper summation/union index is rendered as "?" due to chalk occlusion on the blackboard.',
          suggestion: 'Replace "?" with a finite integer bound such as "n" (i.e. \\bigcup_{i=1}^{n} U_{\\alpha_i}).',
        },
        {
          block_index: 1,
          line: 14,
          end_line: 14,
          excerpt: 'setting $r = \\frac{1}{2} d(x, y) > 0$',
          severity: 'warning',
          category: 'logic',
          description: 'Clarify that $d(x, y) > 0$ follows from $x \\neq y$ by the positive-definiteness axiom of a metric.',
          suggestion: 'Add "(since $x \\neq y \\implies d(x,y) > 0$)" before defining $r$.',
        },
      ],
    },
    ambiguousSections: [
      {
        block_index: 2,
        time_range: '14:22 - 15:40',
        confidence: 0.61,
        has_formula: true,
        board_content: 'K \\subseteq \\bigcup_{i=1}^{?} U_{\\alpha_i}',
        lector_speech: 'Every open cover of K contains a finite subcover U alpha one through U alpha n.',
        reason: 'Low-confidence math block (0.61 < 0.75); 1 critic issue(s) flagged',
        related_issues: [
          {
            block_index: 2,
            line: 18,
            end_line: 18,
            excerpt: 'K \\subseteq \\bigcup_{i=1}^{?} U_{\\alpha_i}',
            severity: 'error',
            category: 'formula',
            description: 'Upper summation/union index is rendered as "?" due to chalk occlusion on the blackboard.',
            suggestion: 'Replace "?" with "n" (\\bigcup_{i=1}^{n} U_{\\alpha_i}).',
          },
        ],
      },
      {
        block_index: 3,
        time_range: '19:05 - 20:10',
        confidence: 0.71,
        has_formula: true,
        board_content: 'd(x, y) \\le d(x, z) + d(z, y) < 2r',
        lector_speech: 'By triangle inequality the distance is strictly less than two r which equals d of x and y.',
        reason: 'Low-confidence math block (0.71 < 0.75)',
        related_issues: [],
      },
    ],
    compilerErrors: [],
    humanNotes: null,
    humanOverrides: [],
    progress: 60,
    createdAt: '2026-03-18T12:13:00Z',
    updatedAt: new Date().toISOString(),
    pdfUrl: null,
    executionTrace: ['preprocessing', 'drafting', 'critic'],
    steps: buildPipelineSteps({
      status: 'hitl_pause',
      conspectStatus: 'critiquing',
      executionTrace: ['preprocessing', 'drafting', 'critic'],
      pendingNodes: ['compiler'],
    }),
    activityLog: [
      {
        id: 'mock-105-1',
        timestamp: '2026-03-18T12:13:08Z',
        kind: 'agent_state',
        stage: 'drafting',
        severity: 'info',
        message: 'Drafting agent generated LaTeX (pass #1)',
      },
      {
        id: 'mock-105-2',
        timestamp: '2026-03-18T12:13:14Z',
        kind: 'agent_state',
        stage: 'critic',
        severity: 'warning',
        message: 'Critic requested revision (2 issues)',
        detail: 'Flagged uncertain upper bound in finite subcover formula and minor proof clarity note.',
      },
      {
        id: 'mock-105-3',
        timestamp: '2026-03-18T12:13:15Z',
        kind: 'session_status',
        stage: 'hitl_pause',
        severity: 'warning',
        message: 'Paused at compiler interrupt for human review',
        detail: 'Low-confidence formula in block #2 (0.61 < 0.75) before compilation.',
      },
    ],
  },
  {
    id: 'job-103',
    threadId: 'job-103',
    title: 'Lecture 3: Darboux Integral',
    courseId: 'math-analysis',
    sourceName: 'lecture-03.mp4',
    status: 'completed',
    sessionStatus: 'completed',
    conspectStatus: 'completed',
    hasPdf: true,
    draftTex: [
      '\\documentclass[11pt,a4paper]{article}',
      '\\usepackage{amsmath,amssymb,amsthm}',
      '\\newtheorem{definition}{Definition}',
      '\\newtheorem{theorem}{Theorem}',
      '\\begin{document}',
      '\\section*{Lecture 3: Darboux Sums \\& Integrability}',
      '',
      '\\begin{definition}[Upper and Lower Darboux Sums]',
      'Given a bounded function $f: [a,b] \\to \\mathbb{R}$ and a partition $P = \\{x_0, x_1, \\dots, x_n\\}$, define',
      '\\[ L(f, P) = \\sum_{i=1}^n m_i \\Delta x_i, \\qquad U(f, P) = \\sum_{i=1}^n M_i \\Delta x_i, \\]',
      'where $m_i = \\inf_{x \\in [x_{i-1}, x_i]} f(x)$ and $M_i = \\sup_{x \\in [x_{i-1}, x_i]} f(x)$.',
      '\\end{definition}',
      '',
      '\\begin{theorem}[Darboux Criterion]',
      'A bounded function $f$ is Riemann integrable on $[a,b]$ if and only if for every $\\varepsilon > 0$ there exists a partition $P$ such that',
      '\\[ U(f, P) - L(f, P) < \\varepsilon. \\]',
      '\\end{theorem}',
      '\\end{document}',
    ].join('\n'),
    critique: {
      accepted: true,
      summary: 'Notation, inf/sup definitions, and Darboux integrability criterion verified cleanly.',
      issues: [],
    },
    ambiguousSections: [],
    compilerErrors: [],
    humanNotes: null,
    humanOverrides: [],
    progress: 100,
    createdAt: '2026-03-17T09:00:00Z',
    updatedAt: new Date().toISOString(),
    pdfUrl: null,
    executionTrace: ['preprocessing', 'drafting', 'critic', 'compiler'],
    steps: buildPipelineSteps({
      status: 'completed',
      executionTrace: ['preprocessing', 'drafting', 'critic', 'compiler'],
    }),
    activityLog: [
      {
        id: 'mock-103-1',
        timestamp: '2026-03-17T09:00:40Z',
        kind: 'agent_state',
        stage: 'critic',
        severity: 'success',
        message: 'Critic approved LaTeX draft',
      },
      {
        id: 'mock-103-2',
        timestamp: '2026-03-17T09:00:46Z',
        kind: 'compiler_log',
        stage: 'compiler',
        severity: 'success',
        message: 'Compiled document.pdf cleanly',
      },
    ],
  },
  {
    id: 'job-102',
    threadId: 'job-102',
    title: 'Lecture 2: Differential Equations',
    courseId: 'linear-algebra',
    sourceName: 'lecture-02.mp4',
    status: 'failed',
    sessionStatus: 'failed',
    conspectStatus: 'failed',
    progress: 20,
    createdAt: '2026-03-16T10:00:00Z',
    updatedAt: new Date().toISOString(),
    pdfUrl: null,
    error: 'Audio transcription failed. The source file may be damaged.',
    executionTrace: [],
    steps: buildPipelineSteps({ status: 'failed', executionTrace: [] }),
    activityLog: [
      {
        id: 'mock-102-1',
        timestamp: '2026-03-16T10:00:09Z',
        kind: 'session_status',
        stage: 'failed',
        severity: 'error',
        message: 'Preprocessing failed',
        detail: 'Audio transcription failed. The source file may be damaged.',
      },
    ],
  },
]

const delay = (ms = 350) => new Promise((resolve) => setTimeout(resolve, ms))

function createMockPdf(title: string) {
  const printableTitle = title.replace(/[^\x20-\x7e]/g, ' ').replace(/[()\\]/g, ' ')
  const stream = `BT\n/F1 18 Tf\n72 720 Td\n(${printableTitle}) Tj\nET\n`
  const objects = [
    '<< /Type /Catalog /Pages 2 0 R >>',
    '<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
    '<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>',
    '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
    `<< /Length ${new TextEncoder().encode(stream).length} >>\nstream\n${stream}endstream`,
  ]
  let document = '%PDF-1.4\n'
  const offsets = [0]
  for (const [index, object] of objects.entries()) {
    offsets.push(new TextEncoder().encode(document).length)
    document += `${index + 1} 0 obj\n${object}\nendobj\n`
  }
  const xrefOffset = new TextEncoder().encode(document).length
  document += `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`
  document += offsets.slice(1).map((offset) => `${String(offset).padStart(10, '0')} 00000 n \n`).join('')
  document += `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xrefOffset}\n%%EOF`
  return new Blob([document], { type: 'application/pdf' })
}

function extractPdfFilename(contentDisposition: string | null, fallbackId: string): string {
  const fallback = fallbackId.endsWith('.pdf') ? fallbackId : `${fallbackId}.pdf`
  if (!contentDisposition) return fallback

  const utf8Match = contentDisposition.match(/filename\*\s*=\s*(?:UTF-8''|utf-8'')([^;\n]+)/i)
  let rawName = utf8Match?.[1]?.trim()
  if (rawName) {
    try {
      rawName = decodeURIComponent(rawName.replace(/^["']|["']$/g, ''))
    } catch {
      rawName = rawName.replace(/^["']|["']$/g, '')
    }
  } else {
    const quotedMatch = contentDisposition.match(/filename\s*=\s*"([^"]+)"/i)
    const bareMatch = contentDisposition.match(/filename\s*=\s*([^;\n]+)/i)
    rawName = (quotedMatch?.[1] ?? bareMatch?.[1] ?? '').trim().replace(/^["']|["']$/g, '')
  }

  const sanitized = rawName.split(/[\\/]/).pop()?.trim()
  if (!sanitized) return fallback
  return sanitized.toLowerCase().endsWith('.pdf') ? sanitized : `${sanitized}.pdf`
}

function savePdf(blob: Blob, fileName: string) {
  const objectUrl = URL.createObjectURL(blob)
  const anchor = document.createElement('a')
  anchor.href = objectUrl
  anchor.download = fileName.toLowerCase().endsWith('.pdf') ? fileName : `${fileName}.pdf`
  anchor.rel = 'noopener'
  anchor.style.display = 'none'
  document.body.appendChild(anchor)
  anchor.click()
  anchor.remove()
  window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000)
}

function createMockEventsForStage(job: LectureJob): StreamEventDto[] {
  const now = new Date().toISOString()
  const trace = job.executionTrace ?? []
  switch (job.status) {
    case 'pending':
      return [
        {
          type: 'session_status',
          session_id: job.id,
          status: 'preprocessing',
          previous_status: 'pending',
          conspect_status: 'pending',
          reason: 'Started audio & keyframe preprocessing',
          hitl_reason: null,
          pending_nodes: [],
          error_message: null,
          has_pdf: false,
          execution_trace: [],
          timestamp: now,
        },
      ]
    case 'preprocessing':
      return [
        {
          type: 'stage_progress',
          session_id: job.id,
          stage: 'preprocessing',
          step_progress: 58,
          detail: 'Batch 1/2 extracted',
          batch_index: 1,
          total_batches: 2,
          timestamp: now,
        },
        {
          type: 'stage_progress',
          session_id: job.id,
          stage: 'preprocessing',
          step_progress: 95,
          detail: 'Batch 2/2 extracted',
          batch_index: 2,
          total_batches: 2,
          timestamp: now,
        },
        {
          type: 'session_status',
          session_id: job.id,
          status: 'agent_loop',
          previous_status: 'preprocessing',
          conspect_status: 'drafting',
          reason: 'Preprocessing complete; starting Drafting agent',
          hitl_reason: null,
          pending_nodes: [],
          error_message: null,
          has_pdf: false,
          execution_trace: ['preprocessing'],
          timestamp: now,
        },
      ]
    case 'drafting':
      return [
        {
          type: 'draft_latex_snapshot',
          session_id: job.id,
          node: 'drafting',
          draft_tex: `\\section*{${job.title}}\n\\[ \\int_a^b f(x)\\,dx \\]`,
          line_count: 42,
          draft_attempts: 1,
          patch_attempts: 0,
          timestamp: now,
        },
        {
          type: 'agent_state',
          session_id: job.id,
          thread_id: job.threadId ?? job.id,
          node: 'drafting',
          conspect_status: 'critiquing',
          draft_attempts: 1,
          patch_attempts: 0,
          critique_accepted: null,
          critique_summary: null,
          critique_issues_count: null,
          error_message: null,
          execution_trace: [...trace, 'drafting'],
          timestamp: now,
        },
      ]
    case 'critic':
      return [
        {
          type: 'agent_state',
          session_id: job.id,
          thread_id: job.threadId ?? job.id,
          node: 'critic',
          conspect_status: 'compiling',
          draft_attempts: 1,
          patch_attempts: 0,
          critique_accepted: true,
          critique_summary: 'Notation, theorems, and derivations verified against DTC blocks.',
          critique_issues_count: 0,
          error_message: null,
          execution_trace: [...trace, 'critic'],
          timestamp: now,
        },
      ]
    case 'compiling':
      return [
        {
          type: 'compiler_log',
          session_id: job.id,
          node: 'compiler',
          success: true,
          log: 'Tectonic compiled document.pdf with 0 errors.',
          errors: [],
          output_filename: 'document.pdf',
          timestamp: now,
        },
        {
          type: 'session_status',
          session_id: job.id,
          status: 'completed',
          previous_status: 'agent_loop',
          conspect_status: 'completed',
          reason: 'LaTeX compilation succeeded',
          hitl_reason: null,
          pending_nodes: [],
          error_message: null,
          has_pdf: true,
          execution_trace: [...trace, 'compiler'],
          timestamp: now,
        },
      ]
    case 'patching':
      return [
        {
          type: 'agent_state',
          session_id: job.id,
          thread_id: job.threadId ?? job.id,
          node: 'patching',
          conspect_status: 'compiling',
          draft_attempts: 1,
          patch_attempts: 1,
          critique_accepted: true,
          critique_summary: null,
          critique_issues_count: null,
          error_message: null,
          execution_trace: [...trace, 'patching'],
          timestamp: now,
        },
      ]
    default:
      return []
  }
}

async function parseErrorDetail(response: Response, fallback: string): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: unknown; message?: unknown }
    if (typeof body.detail === 'string' && body.detail.trim()) return body.detail
    if (typeof body.message === 'string' && body.message.trim()) return body.message
  } catch {
    // Ignore non-JSON error bodies and return the caller fallback.
  }
  return fallback
}

function normalizeJobResponse(raw: unknown): LectureJob {
  if (raw && typeof raw === 'object') {
    if ('job' in raw && raw.job && typeof raw.job === 'object') {
      const candidate = raw.job as LectureJob | SessionDetailResponseDto
      return 'session_id' in candidate ? mapSessionDetailToLectureJob(candidate) : candidate
    }
    if ('session' in raw && raw.session && typeof raw.session === 'object') {
      return mapSessionDetailToLectureJob(raw.session as SessionDetailResponseDto)
    }
    if ('session_id' in raw) {
      return mapSessionDetailToLectureJob(raw as SessionDetailResponseDto)
    }
  }
  throw new Error('Unexpected response format from Nestor API')
}

export async function getCourses(): Promise<CoursesResponse> {
  if (USE_MOCK_DATA) {
    await delay(120)
    return { courses: DEFAULT_COURSES }
  }
  const response = await fetch(`${API_BASE_URL}/courses`, { cache: 'no-store' })
  if (response.status === 404) return { courses: DEFAULT_COURSES }
  if (!response.ok) throw new Error(await parseErrorDetail(response, 'Unable to load courses'))
  return response.json() as Promise<CoursesResponse>
}

function lectureJobToSessionDetailDto(job: LectureJob): SessionDetailResponseDto {
  const sessionStatus: SessionStatus =
    job.sessionStatus ??
    (job.status === 'completed'
      ? 'completed'
      : job.status === 'failed'
        ? 'failed'
        : job.status === 'hitl_pause'
          ? 'hitl_pause'
          : job.status === 'preprocessing' || job.status === 'pending'
            ? job.status
            : 'agent_loop')

  return {
    session_id: job.id,
    thread_id: job.threadId ?? job.id,
    status: sessionStatus,
    conspect_status: job.conspectStatus ?? null,
    is_interrupted: job.isInterrupted ?? job.status === 'hitl_pause',
    pending_nodes: job.pendingNodes ?? [],
    hitl_reason: job.hitlReason ?? null,
    draft_tex: job.draftTex ?? null,
    critique: job.critique ?? null,
    ambiguous_sections: job.ambiguousSections ?? [],
    compiler_errors: job.compilerErrors ?? [],
    execution_trace: job.executionTrace ?? [],
    human_notes: job.humanNotes ?? null,
    human_overrides: job.humanOverrides ?? [],
    has_pdf: job.hasPdf ?? job.status === 'completed',
    error_message: job.error ?? null,
    created_at: job.createdAt,
    updated_at: job.updatedAt,
    started_at: job.startedAt ?? job.createdAt,
    completed_at: job.completedAt ?? (job.status === 'completed' ? job.updatedAt : null),
    title: job.title,
    course_id: job.courseId,
    source_name: job.sourceName,
    pdf_url: job.pdfUrl,
  }
}

export async function getSessions(statusFilter?: SessionStatus): Promise<SessionDetailResponseDto[]> {
  if (USE_MOCK_DATA) {
    await delay(140)
    const dtos = mockJobs.map(lectureJobToSessionDetailDto)
    return statusFilter ? dtos.filter((item) => item.status === statusFilter) : dtos
  }
  const url = new URL(`${API_BASE_URL}/sessions`)
  if (statusFilter) url.searchParams.set('status', statusFilter)
  const response = await fetch(url.toString(), { cache: 'no-store' })
  if (!response.ok) throw new Error(await parseErrorDetail(response, 'Unable to load sessions'))
  return response.json() as Promise<SessionDetailResponseDto[]>
}

export async function getSessionDetail(sessionId: string): Promise<SessionDetailResponseDto> {
  if (USE_MOCK_DATA) {
    await delay(140)
    const job = mockJobs.find((item) => item.id === sessionId)
    if (!job) throw new Error(`Session '${sessionId}' was not found.`)
    return lectureJobToSessionDetailDto(job)
  }
  const response = await fetch(`${API_BASE_URL}/sessions/${encodeURIComponent(sessionId)}`, {
    cache: 'no-store',
  })
  if (!response.ok) throw new Error(await parseErrorDetail(response, 'Unable to load session details'))
  return response.json() as Promise<SessionDetailResponseDto>
}

export async function submitSessionOverrides(
  sessionId: string,
  payload: SessionOverrideRequestDto,
): Promise<SessionDetailResponseDto> {
  if (USE_MOCK_DATA) {
    await delay(320)
    const existing = mockJobs.find((item) => item.id === sessionId)
    if (!existing) throw new Error(`Session '${sessionId}' was not found.`)
    if (existing.status !== 'hitl_pause') {
      throw new Error(`Session '${sessionId}' is in '${existing.status}' state and cannot accept HITL overrides.`)
    }
    if (payload.approve_critique && payload.critique_override) {
      throw new Error("Pass either 'approve_critique=True' or 'critique_override', not both.")
    }

    const now = new Date().toISOString()
    const editedTex = payload.edited_tex !== undefined && payload.edited_tex !== null ? payload.edited_tex : existing.draftTex
    const blockOverrides = payload.block_overrides ?? []
    const overrideByIndex = new Map(blockOverrides.map((item) => [item.block_index, item]))

    const updatedAmbiguous: AmbiguousMathSectionDto[] = (existing.ambiguousSections ?? []).reduce<
      AmbiguousMathSectionDto[]
    >((acc, section) => {
      const override = overrideByIndex.get(section.block_index)
      if (!override) {
        acc.push(section)
        return acc
      }
      const nextConfidence = override.confidence ?? 1.0
      const updatedSection: AmbiguousMathSectionDto = {
        ...section,
        confidence: nextConfidence,
        has_formula: override.has_formula ?? section.has_formula,
        board_content: override.board_content ?? section.board_content,
        lector_speech: override.lector_speech ?? section.lector_speech,
      }
      if (nextConfidence < 0.75 || updatedSection.related_issues.length > 0) {
        acc.push(updatedSection)
      }
      return acc
    }, [])

    let nextCritique: CritiqueReportDto | null = existing.critique ?? null
    if (payload.critique_override) {
      nextCritique = payload.critique_override
    } else if (payload.approve_critique && nextCritique) {
      nextCritique = { ...nextCritique, accepted: true }
    }

    const overrideRecord: HumanOverrideRecordDto = {
      approved: payload.approved ?? true,
      edited_tex_applied: payload.edited_tex !== undefined && payload.edited_tex !== null,
      block_indices_overridden: blockOverrides.map((item) => item.block_index).sort((a, b) => a - b),
      critique_overridden: Boolean(payload.approve_critique || payload.critique_override),
      comment: payload.human_notes ?? payload.reason ?? null,
      timestamp: now,
    }

    const shouldResume = payload.resume ?? true
    const approved = payload.approved ?? true
    let nextStatus: LectureStatus = existing.status
    let nextSessionStatus: SessionStatus = existing.sessionStatus ?? 'hitl_pause'
    let nextConspectStatus: ConspectStatus | null = existing.conspectStatus ?? 'critiquing'
    let nextError: string | undefined = existing.error
    let nextPendingNodes = existing.pendingNodes ?? []
    let nextHitlReason = existing.hitlReason ?? null
    let nextActivity = existing.activityLog

    if (shouldResume && !approved) {
      nextStatus = 'failed'
      nextSessionStatus = 'failed'
      nextConspectStatus = 'failed'
      nextError = payload.reason || 'Rejected during Human-in-the-Loop review.'
      nextPendingNodes = []
      nextHitlReason = null
      nextActivity = appendActivityLog(nextActivity, {
        timestamp: now,
        kind: 'session_status',
        stage: 'failed',
        severity: 'error',
        message: nextError,
      })
    } else if (shouldResume) {
      nextStatus = 'compiling'
      nextSessionStatus = 'agent_loop'
      nextConspectStatus = 'compiling'
      nextError = undefined
      nextPendingNodes = []
      nextHitlReason = null
      nextActivity = appendActivityLog(nextActivity, {
        timestamp: now,
        kind: 'session_status',
        stage: 'compiling',
        severity: 'info',
        message: payload.reason || 'HITL overrides applied; resumed LangGraph compilation',
      })
    } else {
      nextActivity = appendActivityLog(nextActivity, {
        timestamp: now,
        kind: 'agent_state',
        stage: 'hitl_override',
        severity: 'info',
        message: 'Staged LaTeX and DTC edits while paused',
      })
    }

    const updatedJob: LectureJob = {
      ...existing,
      status: nextStatus,
      sessionStatus: nextSessionStatus,
      conspectStatus: nextConspectStatus,
      isInterrupted: nextStatus === 'hitl_pause',
      pendingNodes: nextPendingNodes,
      hitlReason: nextHitlReason,
      draftTex: editedTex,
      critique: nextCritique,
      ambiguousSections: updatedAmbiguous,
      humanNotes: payload.human_notes !== undefined ? payload.human_notes : existing.humanNotes,
      humanOverrides: [...(existing.humanOverrides ?? []), overrideRecord],
      progress: computeLectureProgress(
        nextStatus,
        buildPipelineSteps({
          status: nextStatus,
          conspectStatus: nextConspectStatus,
          executionTrace: existing.executionTrace,
          pendingNodes: nextPendingNodes,
        }),
      ),
      steps: buildPipelineSteps({
        status: nextStatus,
        conspectStatus: nextConspectStatus,
        executionTrace: existing.executionTrace,
        pendingNodes: nextPendingNodes,
      }),
      error: nextError,
      updatedAt: now,
      activityLog: nextActivity,
    }

    mockJobs = mockJobs.map((item) => (item.id === sessionId ? updatedJob : item))
    return lectureJobToSessionDetailDto(updatedJob)
  }

  const response = await fetch(`${API_BASE_URL}/sessions/${encodeURIComponent(sessionId)}/overrides`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  if (!response.ok) throw new Error(await parseErrorDetail(response, 'Unable to submit session overrides'))
  return response.json() as Promise<SessionDetailResponseDto>
}

export function buildSessionOverridePayload(
  input: HitlSubmissionInput,
  resume: boolean,
): SessionOverrideRequestDto {
  const approved = input.approved ?? true
  const effectiveResume = approved ? resume : true
  const payload: SessionOverrideRequestDto = {
    approved,
    resume: effectiveResume,
  }

  if (input.editedTex !== undefined && input.editedTex !== null) {
    payload.edited_tex = input.editedTex
  }
  if (input.blockOverrides && input.blockOverrides.length > 0) {
    payload.block_overrides = input.blockOverrides
  }
  if (input.critiqueOverride) {
    payload.critique_override = input.critiqueOverride
  } else if (input.approveCritique) {
    payload.approve_critique = true
  }
  if (input.humanNotes !== undefined && input.humanNotes !== null && input.humanNotes.trim() !== '') {
    payload.human_notes = input.humanNotes.trim()
  }
  if (input.recompile !== undefined) {
    payload.recompile = input.recompile
  }
  if (input.reason !== undefined && input.reason !== null && input.reason.trim() !== '') {
    payload.reason = input.reason.trim()
  }

  return payload
}

export async function getLectureSession(sessionId: string): Promise<LectureJob> {
  const detail = await getSessionDetail(sessionId)
  return mapSessionDetailToLectureJob(detail)
}

export async function saveHitlDraft(
  sessionId: string,
  input: Omit<HitlSubmissionInput, 'approved'>,
): Promise<LectureJob> {
  const payload = buildSessionOverridePayload({ ...input, approved: true }, false)
  const detail = await submitSessionOverrides(sessionId, payload)
  return mapSessionDetailToLectureJob(detail)
}

export async function submitHitlReview(
  sessionId: string,
  input: HitlSubmissionInput,
): Promise<LectureJob> {
  const payload = buildSessionOverridePayload(input, true)
  const detail = await submitSessionOverrides(sessionId, payload)
  return mapSessionDetailToLectureJob(detail)
}

export function createMockPdfBlobUrl(title: string): string {
  return URL.createObjectURL(createMockPdf(title))
}

export async function getLectures(): Promise<LecturesResponse> {
  if (USE_MOCK_DATA) {
    await delay(160)
    return { lectures: mockJobs }
  }
  const response = await fetch(`${API_BASE_URL}/sessions`, { cache: 'no-store' })
  if (!response.ok) throw new Error(await parseErrorDetail(response, 'Unable to load lecture sessions'))
  const data: unknown = await response.json()
  if (Array.isArray(data)) {
    return {
      lectures: (data as SessionDetailResponseDto[]).map((item) => mapSessionDetailToLectureJob(item)),
    }
  }
  if (data && typeof data === 'object') {
    if ('sessions' in data && Array.isArray(data.sessions)) {
      return {
        lectures: (data.sessions as SessionDetailResponseDto[]).map((item) =>
          mapSessionDetailToLectureJob(item),
        ),
      }
    }
    if ('lectures' in data && Array.isArray(data.lectures)) {
      return {
        lectures: (data.lectures as Array<SessionDetailResponseDto | LectureJob>).map((item) =>
          'session_id' in item ? mapSessionDetailToLectureJob(item) : item,
        ),
      }
    }
  }
  throw new Error('Unexpected response format from /sessions')
}

export async function uploadLecture(payload: UploadLecturePayload): Promise<UploadLectureResponse> {
  if (USE_MOCK_DATA) {
    await delay(500)
    const { file, courseId } = payload
    const sourceName = file.name
    const now = new Date().toISOString()
    const id = `job-${Date.now()}`
    const prepSteps = buildPipelineSteps({ status: 'preprocessing', executionTrace: [] })
    const job: LectureJob = {
      id,
      threadId: id,
      title: sourceName.replace(/\.(mp4|mkv|mov|webm)$/i, '').replace(/[-_]+/g, ' '),
      courseId,
      sourceName,
      status: 'preprocessing',
      sessionStatus: 'preprocessing',
      conspectStatus: 'pending',
      progress: computeLectureProgress('preprocessing', prepSteps),
      createdAt: now,
      updatedAt: now,
      pdfUrl: null,
      executionTrace: [],
      steps: prepSteps,
      activityLog: [
        {
          id: `${now}|session_status|preprocessing|Upload accepted`,
          timestamp: now,
          kind: 'session_status',
          stage: 'preprocessing',
          severity: 'info',
          message: `Uploaded ${sourceName}; starting preprocessing`,
        },
      ],
    }
    mockJobs = [job, ...mockJobs]
    return { job }
  }
  const formData = new FormData()
  formData.append('course_id', payload.courseId)
  formData.append('file', payload.file)
  const response = await fetch(`${API_BASE_URL}/sessions`, { method: 'POST', body: formData })
  if (!response.ok) throw new Error(await parseErrorDetail(response, 'Lecture upload failed'))
  return { job: normalizeJobResponse(await response.json()) }
}

export async function downloadLecturePdf(lectureId: string): Promise<void> {
  if (USE_MOCK_DATA) {
    await delay(250)
    const job = mockJobs.find((item) => item.id === lectureId)
    if (!job) throw new Error('Lecture session not found.')
    if (job.status === 'hitl_pause') {
      throw new Error('Compiled PDF is not available yet — session is paused for HITL review before compilation.')
    }
    if (job.status === 'failed') {
      throw new Error('Compiled PDF is unavailable because TeX compilation failed.')
    }
    if (job.status !== 'completed' || job.hasPdf === false) {
      throw new Error('Compiled PDF is not available yet — wait for compilation to finish.')
    }
    savePdf(createMockPdf(job.title), `${job.title}.pdf`)
    return
  }
  let response: Response
  try {
    response = await fetch(`${API_BASE_URL}/sessions/${encodeURIComponent(lectureId)}/pdf`, {
      cache: 'no-store',
    })
  } catch (err) {
    throw new Error(
      err instanceof Error && err.message
        ? `Network error while downloading PDF: ${err.message}`
        : 'Network error while downloading lecture PDF.',
    )
  }
  if (!response.ok) throw new Error(await parseErrorDetail(response, 'Unable to download lecture PDF'))
  const contentType = response.headers.get('content-type') ?? ''
  if (!contentType.toLowerCase().includes('application/pdf')) {
    throw new Error(
      `Expected application/pdf response when downloading PDF, received '${contentType || 'unknown'}'.`,
    )
  }
  const blob = await response.blob()
  if (blob.size === 0) {
    throw new Error('Downloaded PDF artifact is empty.')
  }
  const fileName = extractPdfFilename(response.headers.get('Content-Disposition'), lectureId)
  savePdf(blob, fileName)
}

export async function replaceLecture(lectureId: string, formData: FormData): Promise<UploadLectureResponse> {
  if (USE_MOCK_DATA) {
    await delay(400)
    const previous = mockJobs.find((job) => job.id === lectureId)
    if (!previous) throw new Error('Lecture not found')
    const file = formData.get('file')
    if (!(file instanceof File)) throw new Error('Replacement video is required')
    const now = new Date().toISOString()
    const prepSteps = buildPipelineSteps({ status: 'preprocessing', executionTrace: [] })
    const job: LectureJob = {
      ...previous,
      sourceName: file.name,
      title: file.name.replace(/\.(mp4|mkv|mov|webm)$/i, '').replace(/[-_]+/g, ' '),
      status: 'preprocessing',
      sessionStatus: 'preprocessing',
      conspectStatus: 'pending',
      progress: computeLectureProgress('preprocessing', prepSteps),
      pdfUrl: null,
      error: undefined,
      hitlReason: null,
      executionTrace: [],
      updatedAt: now,
      steps: prepSteps,
      activityLog: appendActivityLog(previous.activityLog, {
        timestamp: now,
        kind: 'session_status',
        stage: 'preprocessing',
        severity: 'info',
        message: `Replaced source with ${file.name}; restarting preprocessing`,
      }),
    }
    mockJobs = mockJobs.map((item) => (item.id === lectureId ? job : item))
    return { job }
  }
  const response = await fetch(`${API_BASE_URL}/sessions/${encodeURIComponent(lectureId)}/replace`, {
    method: 'POST',
    body: formData,
  })
  if (!response.ok) throw new Error(await parseErrorDetail(response, 'Unable to replace lecture source'))
  return { job: normalizeJobResponse(await response.json()) }
}

export async function retryLecture(lectureId: string): Promise<UploadLectureResponse> {
  if (USE_MOCK_DATA) {
    await delay(350)
    const previous = mockJobs.find((job) => job.id === lectureId)
    if (!previous) throw new Error('Lecture not found')
    const now = new Date().toISOString()
    const nextStatus: LectureStatus = previous.status === 'hitl_pause' ? 'compiling' : 'preprocessing'
    const nextSteps = buildPipelineSteps({
      status: nextStatus,
      executionTrace: nextStatus === 'compiling' ? previous.executionTrace : [],
    })
    const job: LectureJob = {
      ...previous,
      status: nextStatus,
      sessionStatus: nextStatus === 'compiling' ? 'agent_loop' : 'preprocessing',
      conspectStatus: nextStatus === 'compiling' ? 'compiling' : 'pending',
      isInterrupted: false,
      pendingNodes: [],
      hitlReason: null,
      progress: computeLectureProgress(nextStatus, nextSteps),
      pdfUrl: null,
      error: undefined,
      updatedAt: now,
      steps: nextSteps,
      activityLog: appendActivityLog(previous.activityLog, {
        timestamp: now,
        kind: 'session_status',
        stage: nextStatus,
        severity: 'info',
        message:
          previous.status === 'hitl_pause'
            ? 'Human review approved; resuming compilation'
            : 'Retrying pipeline from preprocessing',
      }),
    }
    mockJobs = mockJobs.map((item) => (item.id === lectureId ? job : item))
    return { job }
  }

  const current = await getSessionDetail(lectureId)
  if (current.status === 'hitl_pause') {
    const resumed = await submitSessionOverrides(lectureId, {
      approved: true,
      resume: true,
      recompile: true,
      reason: 'Approved from dashboard',
    })
    return { job: mapSessionDetailToLectureJob(resumed) }
  }

  const response = await fetch(`${API_BASE_URL}/sessions/${encodeURIComponent(lectureId)}/retry`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({}),
  })
  if (!response.ok) throw new Error(await parseErrorDetail(response, 'Unable to retry lecture'))
  return { job: normalizeJobResponse(await response.json()) }
}

export async function cancelLecture(lectureId: string): Promise<UploadLectureResponse> {
  if (USE_MOCK_DATA) {
    await delay(300)
    const previous = mockJobs.find((job) => job.id === lectureId)
    if (!previous) throw new Error('Lecture not found')
    if (TERMINAL_LECTURE_STATUSES.has(previous.status)) {
      throw new Error(`Cannot cancel lecture in '${previous.status}' state`)
    }
    const now = new Date().toISOString()
    const nextSteps = buildPipelineSteps({
      status: 'failed',
      conspectStatus: previous.conspectStatus,
      executionTrace: previous.executionTrace,
      pendingNodes: previous.pendingNodes,
      previousSteps: previous.steps,
      activeStepDetail: 'Cancelled by user',
    })
    const job: LectureJob = {
      ...previous,
      status: 'failed',
      sessionStatus: 'failed',
      isInterrupted: false,
      pendingNodes: [],
      hitlReason: null,
      error: 'Session cancelled by user.',
      updatedAt: now,
      steps: nextSteps,
      activityLog: appendActivityLog(previous.activityLog, {
        timestamp: now,
        kind: 'session_status',
        stage: 'failed',
        severity: 'warning',
        message: 'Pipeline cancelled by user',
      }),
    }
    mockJobs = mockJobs.map((item) => (item.id === lectureId ? job : item))
    return { job }
  }

  const response = await fetch(`${API_BASE_URL}/sessions/${encodeURIComponent(lectureId)}/cancel`, {
    method: 'POST',
  })
  if (!response.ok) throw new Error(await parseErrorDetail(response, 'Unable to cancel lecture pipeline'))
  return { job: normalizeJobResponse(await response.json()) }
}

export async function deleteLecture(lectureId: string): Promise<void> {
  if (USE_MOCK_DATA) {
    await delay(250)
    const exists = mockJobs.some((job) => job.id === lectureId)
    if (!exists) throw new Error('Lecture not found')
    mockJobs = mockJobs.filter((item) => item.id !== lectureId)
    return
  }

  const response = await fetch(`${API_BASE_URL}/sessions/${encodeURIComponent(lectureId)}`, {
    method: 'DELETE',
  })
  if (!response.ok) throw new Error(await parseErrorDetail(response, 'Unable to delete lecture'))
}

export interface SessionStreamHandlers {
  onOpen?: () => void
  onEvent: (event: StreamEventDto) => void
  onError?: (message: string) => void
  onClose?: (clean: boolean, code?: number, reason?: string) => void
}

export function subscribeToSessionEvents(
  sessionId: string,
  handlers: SessionStreamHandlers,
): () => void {
  if (USE_MOCK_DATA) {
    let closed = false
    const openTimer = window.setTimeout(() => {
      if (!closed) handlers.onOpen?.()
    }, 0)
    const timer = window.setInterval(() => {
      if (closed) return
      const current = mockJobs.find((job) => job.id === sessionId)
      if (!current || TERMINAL_LECTURE_STATUSES.has(current.status) || current.status === 'hitl_pause') {
        return
      }
      const events = createMockEventsForStage(current)
      let updated = current
      for (const event of events) {
        updated = applyStreamEvent(updated, event)
        handlers.onEvent(event)
      }
      mockJobs = mockJobs.map((item) => (item.id === sessionId ? updated : item))
      if (TERMINAL_LECTURE_STATUSES.has(updated.status)) {
        window.clearInterval(timer)
        handlers.onClose?.(true, 1000, 'Session terminated')
      }
    }, 1800)

    return () => {
      closed = true
      window.clearTimeout(openTimer)
      window.clearInterval(timer)
    }
  }

  let closedByClient = false
  const socket = new WebSocket(
    getSessionWebSocketUrl(sessionId, { replay: true, closeOnComplete: true }),
  )
  const keepalive = window.setInterval(() => {
    if (socket.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({ type: 'ping' }))
    }
  }, 25_000)

  socket.onopen = () => {
    if (!closedByClient) {
      handlers.onOpen?.()
    }
  }

  socket.onmessage = (messageEvent) => {
    try {
      const parsed = JSON.parse(String(messageEvent.data)) as StreamEventDto
      if (parsed.type === 'error') {
        handlers.onError?.(parsed.detail || 'WebSocket stream reported an error.')
      }
      handlers.onEvent(parsed)
    } catch {
      handlers.onError?.('Received malformed WebSocket event payload.')
    }
  }

  socket.onerror = () => {
    if (!closedByClient) {
      handlers.onError?.(`WebSocket connection error for session ${sessionId}.`)
    }
  }

  socket.onclose = (closeEvent) => {
    window.clearInterval(keepalive)
    if (!closedByClient) {
      handlers.onClose?.(closeEvent.code === 1000, closeEvent.code, closeEvent.reason)
    }
  }

  return () => {
    closedByClient = true
    window.clearInterval(keepalive)
    if (socket.readyState === WebSocket.OPEN || socket.readyState === WebSocket.CONNECTING) {
      socket.close(1000, 'Client unsubscribed')
    }
  }
}

// ---------------------------------------------------------------------------
// Admin API client methods (Statistics, Live Logs, Runtime Config)
// ---------------------------------------------------------------------------

export class AdminApiError extends Error {
  readonly status: number

  constructor(message: string, status: number) {
    super(message)
    this.name = 'AdminApiError'
    this.status = status
  }
}

function resolveAdminHeaders(adminToken?: string, includeJsonContentType = false): HeadersInit {
  const headers: Record<string, string> = {}
  if (includeJsonContentType) {
    headers['Content-Type'] = 'application/json'
  }
  const token =
    adminToken?.trim() ||
    (typeof window !== 'undefined' ? window.localStorage.getItem('nestor_admin_token')?.trim() : undefined) ||
    process.env.NEXT_PUBLIC_ADMIN_TOKEN?.trim()
  if (token) {
    headers['X-Admin-Token'] = token
  }
  return headers
}

let mockRuntimeConfig: RuntimeConfig = {
  pipeline_mode: 'demo',
  log_level: 'INFO',
  hitl_pause_after_preprocessing: false,
  hitl_pause_on_low_confidence: true,
  hitl_pause_before_compile_on_ambiguous_math: true,
  hitl_confidence_threshold: 0.75,
  hitl_pause_on_unresolved_critique: true,
  hitl_pause_before_completion: false,
  llm_drafting_model: 'google/gemini-2.5-pro',
  llm_drafting_temperature: 0.2,
  llm_critic_model: 'google/gemini-2.5-flash',
  llm_critic_temperature: 0.0,
  llm_patcher_model: 'google/gemini-2.5-flash',
  llm_patcher_temperature: 0.0,
  multimodal_model: 'gemini-2.5-flash',
  fps: 0.5,
  segment_duration: 300,
}

let mockRuntimeOverrides: Record<string, unknown> = {
  pipeline_mode: 'demo',
  hitl_pause_on_low_confidence: true,
}

const MOCK_SECRETS = {
  admin_token: 'nest***7f9a',
  database_url: 'postgresql+asyncpg://nestor:***@localhost:5432/nestor',
  gemini_api_key: 'AIza***k9Q2',
  openrouter_api_key: 'sk-o***41bc',
  langfuse_public_key: 'pk-l***8821',
  langfuse_secret_key: 'sk-l***09fa',
}

let mockAdminLogs: AdminLogEntry[] = [
  {
    timestamp: new Date(Date.now() - 180_000).toISOString(),
    level: 'INFO',
    logger: 'nestor.web.server',
    request_id: 'req-8a1f2c',
    message: 'FastAPI server initialized with RuntimeConfigStore and RingBufferLogHandler',
    exception: null,
  },
  {
    timestamp: new Date(Date.now() - 140_000).toISOString(),
    level: 'INFO',
    logger: 'nestor.pipeline.preprocess',
    request_id: 'req-4b9d10',
    message: 'Extracted 148 keyframes at 0.5 fps and normalized 16kHz mono audio track',
    exception: null,
  },
  {
    timestamp: new Date(Date.now() - 95_000).toISOString(),
    level: 'DEBUG',
    logger: 'nestor.agents.drafting',
    request_id: 'req-4b9d10',
    message: 'Drafting node produced 214 lines of LaTeX across 6 DTC blocks',
    exception: null,
  },
  {
    timestamp: new Date(Date.now() - 62_000).toISOString(),
    level: 'WARNING',
    logger: 'nestor.agents.critic',
    request_id: 'req-4b9d10',
    message: 'Low confidence math transcription detected in block #3 (confidence=0.62 < 0.75)',
    exception: null,
  },
  {
    timestamp: new Date(Date.now() - 28_000).toISOString(),
    level: 'ERROR',
    logger: 'nestor.adapters.latex',
    request_id: 'req-9e7c31',
    message: 'pdflatex compilation failed with exit code 1: Undefined control sequence \\mathbbm',
    exception: 'LatexCompileError: ! Undefined control sequence. l.42 \\mathbbm{R}',
  },
  {
    timestamp: new Date(Date.now() - 10_000).toISOString(),
    level: 'INFO',
    logger: 'nestor.audit',
    request_id: 'req-2c5a08',
    message: 'Admin inspected runtime configuration snapshot',
    exception: null,
  },
]

function computeMockAdminStats(): AdminStatsResponse {
  const total = mockJobs.length
  const completed = mockJobs.filter((j) => j.status === 'completed').length
  const failed = mockJobs.filter((j) => j.status === 'failed').length
  const paused = mockJobs.filter((j) => j.status === 'hitl_pause').length
  const pending = mockJobs.filter((j) => j.status === 'pending').length
  const active = total - completed - failed - paused - pending

  const byCourse = new Map<
    string,
    {
      course_id: string | null
      course_name: string
      total_sessions: number
      completed_sessions: number
      failed_sessions: number
      paused_sessions: number
    }
  >()

  for (const job of mockJobs) {
    const courseName =
      DEFAULT_COURSES.find((c) => c.id === job.courseId)?.name ?? job.courseId ?? 'Unassigned'
    const key = job.courseId || 'unassigned'
    const entry = byCourse.get(key) ?? {
      course_id: job.courseId || null,
      course_name: courseName,
      total_sessions: 0,
      completed_sessions: 0,
      failed_sessions: 0,
      paused_sessions: 0,
    }
    entry.total_sessions += 1
    if (job.status === 'completed') entry.completed_sessions += 1
    else if (job.status === 'failed') entry.failed_sessions += 1
    else if (job.status === 'hitl_pause') entry.paused_sessions += 1
    byCourse.set(key, entry)
  }

  return {
    total_sessions: total,
    completed_sessions: completed,
    failed_sessions: failed,
    paused_sessions: paused,
    pending_sessions: pending,
    active_sessions: Math.max(0, active),
    success_rate: total > 0 ? completed / total : 0,
    stage_durations: {
      preprocessing_seconds: 18.4,
      conspect_seconds: 26.7,
      compile_seconds: 4.2,
    },
    error_breakdown: [
      { category: 'undefined_control_sequence', count: Math.max(1, failed) },
      { category: 'low_confidence_math', count: paused },
    ],
    course_distribution: Array.from(byCourse.values()),
  }
}

export async function getAdminStats(adminToken?: string): Promise<AdminStatsResponse> {
  if (USE_MOCK_DATA) {
    await delay(180)
    return computeMockAdminStats()
  }

  const response = await fetch(`${API_BASE_URL}/admin/stats`, {
    headers: resolveAdminHeaders(adminToken),
  })
  if (!response.ok) {
    throw new AdminApiError(
      await parseErrorDetail(response, 'Unable to load admin statistics'),
      response.status,
    )
  }
  return (await response.json()) as AdminStatsResponse
}

export async function getAdminLogs(
  query: AdminLogsQuery = {},
  adminToken?: string,
): Promise<AdminLogsResponse> {
  if (USE_MOCK_DATA) {
    await delay(150)
    const {
      level,
      logger,
      request_id,
      search,
      limit = 100,
      offset = 0,
      order = 'desc',
    } = query

    const filtered = mockAdminLogs.filter((entry) => {
      if (level && entry.level.toUpperCase() !== level.trim().toUpperCase()) return false
      if (logger && !entry.logger.toLowerCase().includes(logger.trim().toLowerCase())) return false
      if (request_id && entry.request_id !== request_id.trim()) return false
      if (search) {
        const needle = search.trim().toLowerCase()
        const inMessage = entry.message.toLowerCase().includes(needle)
        const inException = entry.exception?.toLowerCase().includes(needle) ?? false
        if (!inMessage && !inException) return false
      }
      return true
    })

    const ordered = order === 'desc' ? [...filtered].reverse() : filtered
    const items = ordered.slice(offset, offset + limit)
    return {
      items,
      total: filtered.length,
      limit,
      offset,
      has_more: offset + items.length < filtered.length,
      buffer_capacity: 1000,
    }
  }

  const params = new URLSearchParams()
  if (query.level) params.set('level', query.level)
  if (query.logger) params.set('logger', query.logger)
  if (query.request_id) params.set('request_id', query.request_id)
  if (query.search) params.set('search', query.search)
  if (query.limit !== undefined) params.set('limit', String(query.limit))
  if (query.offset !== undefined) params.set('offset', String(query.offset))
  if (query.order) params.set('order', query.order)

  const qs = params.toString()
  const url = `${API_BASE_URL}/admin/logs${qs ? `?${qs}` : ''}`
  const response = await fetch(url, {
    headers: resolveAdminHeaders(adminToken),
  })
  if (!response.ok) {
    throw new AdminApiError(
      await parseErrorDetail(response, 'Unable to load admin logs'),
      response.status,
    )
  }
  return (await response.json()) as AdminLogsResponse
}

export interface AdminLogStreamHandlers {
  onOpen?: () => void
  onLog: (entry: AdminLogEntry) => void
  onError?: (message: string) => void
  onClose?: (clean: boolean, code?: number, reason?: string) => void
}

export function getAdminLogsWebSocketUrl(
  query: Omit<AdminLogsQuery, 'limit' | 'offset' | 'order'> & { tail?: number } = {},
): string {
  const configuredWsBase = process.env.NEXT_PUBLIC_WS_URL?.replace(/\/+$/, '')
  let wsBase: string
  if (configuredWsBase) {
    wsBase = configuredWsBase
  } else {
    try {
      const parsed = new URL(API_BASE_URL)
      const protocol = parsed.protocol === 'https:' ? 'wss:' : 'ws:'
      wsBase = `${protocol}//${parsed.host}`
    } catch {
      const protocol = typeof window !== 'undefined' && window.location.protocol === 'https:' ? 'wss:' : 'ws:'
      const host = typeof window !== 'undefined' ? window.location.host : 'localhost:8000'
      wsBase = `${protocol}//${host}`
    }
  }

  let apiPathPrefix = '/api/v1'
  try {
    const parsed = new URL(API_BASE_URL)
    apiPathPrefix = parsed.pathname.replace(/\/+$/, '') || '/api/v1'
  } catch {
    apiPathPrefix = '/api/v1'
  }

  const params = new URLSearchParams()
  if (query.level) params.set('level', query.level)
  if (query.logger) params.set('logger', query.logger)
  if (query.request_id) params.set('request_id', query.request_id)
  if (query.search) params.set('search', query.search)
  if (query.tail !== undefined) params.set('tail', String(query.tail))

  const qs = params.toString()
  return `${wsBase}${apiPathPrefix}/admin/logs/ws${qs ? `?${qs}` : ''}`
}

export function subscribeToAdminLogs(
  query: Omit<AdminLogsQuery, 'limit' | 'offset' | 'order'> & { tail?: number },
  handlers: AdminLogStreamHandlers,
): () => void {
  if (USE_MOCK_DATA) {
    let closed = false
    let tick = 0
    const openTimer = window.setTimeout(() => {
      if (!closed) handlers.onOpen?.()
    }, 50)

    const mockMessages: Array<{ level: string; logger: string; message: string }> = [
      { level: 'INFO', logger: 'nestor.pipeline.worker', message: 'Heartbeat ok; active worker slots=2/4' },
      { level: 'DEBUG', logger: 'nestor.agents.drafting', message: 'Streaming LaTeX section \\subsection{Eigenvalues}' },
      { level: 'INFO', logger: 'nestor.adapters.latex', message: 'pdflatex pass 2/2 completed in 1.42s' },
      { level: 'WARNING', logger: 'nestor.agents.critic', message: 'Minor notation inconsistency flagged for review' },
    ]

    const timer = window.setInterval(() => {
      if (closed) return
      const sample = mockMessages[tick % mockMessages.length]
      tick += 1
      const entry: AdminLogEntry = {
        timestamp: new Date().toISOString(),
        level: sample.level,
        logger: sample.logger,
        request_id: `req-${(100000 + tick * 7919).toString(16).slice(0, 6)}`,
        message: sample.message,
        exception: null,
      }
      mockAdminLogs = [...mockAdminLogs.slice(-199), entry]
      if (query.level && entry.level.toUpperCase() !== query.level.toUpperCase()) return
      if (query.request_id && entry.request_id !== query.request_id) return
      if (query.search && !entry.message.toLowerCase().includes(query.search.toLowerCase())) return
      handlers.onLog(entry)
    }, 3500)

    return () => {
      closed = true
      window.clearTimeout(openTimer)
      window.clearInterval(timer)
    }
  }

  let closedByClient = false
  const socket = new WebSocket(getAdminLogsWebSocketUrl(query))
  const keepalive = window.setInterval(() => {
    if (socket.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({ type: 'ping' }))
    }
  }, 25_000)

  socket.onopen = () => {
    if (!closedByClient) handlers.onOpen?.()
  }

  socket.onmessage = (messageEvent) => {
    try {
      const parsed = JSON.parse(String(messageEvent.data)) as
        | AdminLogStreamEvent
        | { type: 'error'; detail?: string }
        | { type: 'pong' }
      if (parsed.type === 'log') {
        handlers.onLog({
          timestamp: parsed.timestamp,
          level: parsed.level,
          logger: parsed.logger,
          request_id: parsed.request_id,
          message: parsed.message,
          exception: parsed.exception,
        })
      } else if (parsed.type === 'error') {
        handlers.onError?.(parsed.detail || 'Admin log stream error.')
      }
    } catch {
      handlers.onError?.('Received malformed log stream payload.')
    }
  }

  socket.onerror = () => {
    if (!closedByClient) handlers.onError?.('WebSocket connection error on admin log stream.')
  }

  socket.onclose = (closeEvent) => {
    window.clearInterval(keepalive)
    if (!closedByClient) {
      handlers.onClose?.(closeEvent.code === 1000, closeEvent.code, closeEvent.reason)
    }
  }

  return () => {
    closedByClient = true
    window.clearInterval(keepalive)
    if (socket.readyState === WebSocket.OPEN || socket.readyState === WebSocket.CONNECTING) {
      socket.close(1000, 'Client unsubscribed')
    }
  }
}

export async function getAdminConfig(adminToken?: string): Promise<AdminConfigResponse> {
  if (USE_MOCK_DATA) {
    await delay(160)
    return {
      config: { ...mockRuntimeConfig },
      overrides: { ...mockRuntimeOverrides },
      whitelist: Object.keys(mockRuntimeConfig).sort(),
      secrets: { ...MOCK_SECRETS },
    }
  }

  const response = await fetch(`${API_BASE_URL}/admin/config`, {
    headers: resolveAdminHeaders(adminToken),
  })
  if (!response.ok) {
    throw new AdminApiError(
      await parseErrorDetail(response, 'Unable to load runtime configuration'),
      response.status,
    )
  }
  return (await response.json()) as AdminConfigResponse
}

export async function updateAdminConfig(
  patch: RuntimeConfigUpdate,
  adminToken?: string,
): Promise<AdminConfigResponse> {
  if (USE_MOCK_DATA) {
    await delay(220)
    mockRuntimeConfig = { ...mockRuntimeConfig, ...patch }
    mockRuntimeOverrides = { ...mockRuntimeOverrides, ...patch }
    mockAdminLogs = [
      ...mockAdminLogs.slice(-199),
      {
        timestamp: new Date().toISOString(),
        level: 'INFO',
        logger: 'nestor.audit',
        request_id: 'req-mock-cfg',
        message: `Admin config updated changed_keys=${JSON.stringify(Object.keys(patch).sort())}`,
        exception: null,
      },
    ]
    return {
      config: { ...mockRuntimeConfig },
      overrides: { ...mockRuntimeOverrides },
      whitelist: Object.keys(mockRuntimeConfig).sort(),
      secrets: { ...MOCK_SECRETS },
    }
  }

  const response = await fetch(`${API_BASE_URL}/admin/config`, {
    method: 'PATCH',
    headers: resolveAdminHeaders(adminToken, true),
    body: JSON.stringify(patch),
  })
  if (!response.ok) {
    throw new AdminApiError(
      await parseErrorDetail(response, 'Unable to update runtime configuration'),
      response.status,
    )
  }
  return (await response.json()) as AdminConfigResponse
}

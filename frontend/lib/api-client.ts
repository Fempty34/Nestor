import type {
  AgentActivityEntry,
  AgentStateEventDto,
  CompilerLogEventDto,
  ConspectStatus,
  Course,
  DraftLatexSnapshotEventDto,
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

const STAGE_PROGRESS: Record<LectureStatus, number> = {
  pending: 4,
  preprocessing: 18,
  drafting: 38,
  critic: 58,
  compiling: 78,
  patching: 90,
  hitl_pause: 65,
  completed: 100,
  failed: 0,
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
          return 'completed'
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

export function buildPipelineSteps(params: {
  status: LectureStatus
  conspectStatus?: ConspectStatus | null
  executionTrace?: string[]
  pendingNodes?: string[]
  previousSteps?: PipelineStep[]
}): PipelineStep[] {
  const { status, conspectStatus = null, executionTrace = [], pendingNodes = [], previousSteps = [] } = params
  const visited = new Set(
    executionTrace
      .map((node) => normalizeNodeToStepId(node))
      .filter((id): id is Exclude<PipelineStepId, 'hitl_pause'> => id !== null && id !== 'hitl_pause'),
  )
  const previousMap = new Map(previousSteps.map((step) => [step.id, step]))

  if (status === 'completed') {
    return NESTOR_STEP_DEFINITIONS.map((def) => ({
      id: def.id,
      label: def.label,
      status: 'completed' as PipelineStepStatus,
      progress: 100,
      detail: def.id === 'patching' && !visited.has('patching') ? 'Clean compile' : undefined,
    }))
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
      }
    }
    if (index === targetIndex) {
      if (status === 'failed') {
        return { id: def.id, label: def.label, status: 'failed', progress: prev?.progress ?? 50 }
      }
      if (status === 'hitl_pause') {
        return {
          id: def.id,
          label: def.label,
          status: 'hitl_pause',
          progress: prev?.progress ?? 60,
          detail: 'Awaiting review',
        }
      }
      return {
        id: def.id,
        label: def.label,
        status: 'processing',
        progress: prev?.status === 'processing' ? prev.progress : 45,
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
  if (status === 'hitl_pause' || status === 'failed') {
    const completedSteps = steps.filter((step) => step.status === 'completed').length
    return Math.max(12, Math.round((completedSteps / Math.max(1, steps.length)) * 100))
  }
  return STAGE_PROGRESS[status]
}

function buildPdfUrl(sessionId: string, hasPdf: boolean, explicitPdfUrl?: string | null): string | null {
  if (explicitPdfUrl) return explicitPdfUrl
  if (!hasPdf) return null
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

export function applyStreamEvent(lecture: LectureJob, event: StreamEventDto): LectureJob {
  if (event.type === 'pong') return lecture

  if (event.type === 'session_status') {
    const status = resolveLectureStatus(event.status, event.conspect_status ?? lecture.conspectStatus)
    const steps = buildPipelineSteps({
      status,
      conspectStatus: event.conspect_status ?? lecture.conspectStatus,
      executionTrace: event.execution_trace,
      pendingNodes: event.pending_nodes,
      previousSteps: lecture.steps,
    })
    const progress = computeLectureProgress(status, steps)
    const severity =
      status === 'failed'
        ? 'error'
        : status === 'completed'
          ? 'success'
          : status === 'hitl_pause'
            ? 'warning'
            : 'info'

    return {
      ...lecture,
      status,
      sessionStatus: event.status,
      conspectStatus: event.conspect_status ?? lecture.conspectStatus,
      isInterrupted: status === 'hitl_pause',
      pendingNodes: event.pending_nodes,
      hitlReason: event.hitl_reason ?? (status === 'hitl_pause' ? lecture.hitlReason : null),
      hasPdf: event.has_pdf,
      executionTrace: event.execution_trace,
      progress,
      steps,
      updatedAt: event.timestamp,
      error: status === 'completed' ? undefined : event.error_message ?? lecture.error,
      pdfUrl: buildPdfUrl(lecture.id, event.has_pdf, lecture.pdfUrl),
      activityLog: appendActivityLog(lecture.activityLog, {
        timestamp: event.timestamp,
        kind: 'session_status',
        stage: status,
        severity,
        message: event.reason || `Session entered ${status}`,
        detail: event.hitl_reason || event.error_message || undefined,
      }),
    }
  }

  if (event.type === 'agent_state') {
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
    const steps = buildPipelineSteps({
      status,
      conspectStatus: event.conspect_status ?? lecture.conspectStatus,
      executionTrace,
      pendingNodes: lecture.pendingNodes,
      previousSteps: lecture.steps,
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
      activityLog: appendActivityLog(lecture.activityLog, formatAgentStateEntry(event)),
    }
  }

  if (event.type === 'compiler_log') {
    const firstError = event.errors[0]
    const detail = firstError
      ? `Line ${firstError.line ?? '?'}: ${firstError.message}`
      : event.log.trim() || undefined
    return {
      ...lecture,
      compilerErrors: event.errors,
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
    return {
      ...lecture,
      draftTex: event.draft_tex,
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
        severity: 'success',
        message: 'Critic approved LaTeX draft',
        detail: 'Mathematical structure verified; flagged 1 low-confidence OCR symbol.',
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

function savePdf(blob: Blob, fileName: string) {
  const objectUrl = URL.createObjectURL(blob)
  const anchor = document.createElement('a')
  anchor.href = objectUrl
  anchor.download = fileName.endsWith('.pdf') ? fileName : `${fileName}.pdf`
  anchor.click()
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

export async function getSessions(statusFilter?: SessionStatus): Promise<SessionDetailResponseDto[]> {
  const url = new URL(`${API_BASE_URL}/sessions`)
  if (statusFilter) url.searchParams.set('status', statusFilter)
  const response = await fetch(url.toString(), { cache: 'no-store' })
  if (!response.ok) throw new Error(await parseErrorDetail(response, 'Unable to load sessions'))
  return response.json() as Promise<SessionDetailResponseDto[]>
}

export async function getSessionDetail(sessionId: string): Promise<SessionDetailResponseDto> {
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
  const response = await fetch(`${API_BASE_URL}/sessions/${encodeURIComponent(sessionId)}/overrides`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
  if (!response.ok) throw new Error(await parseErrorDetail(response, 'Unable to submit session overrides'))
  return response.json() as Promise<SessionDetailResponseDto>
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
    const job: LectureJob = {
      id,
      threadId: id,
      title: sourceName.replace(/\.(mp4|mkv|mov|webm)$/i, '').replace(/[-_]+/g, ' '),
      courseId,
      sourceName,
      status: 'preprocessing',
      sessionStatus: 'preprocessing',
      conspectStatus: 'pending',
      progress: STAGE_PROGRESS.preprocessing,
      createdAt: now,
      updatedAt: now,
      pdfUrl: null,
      executionTrace: [],
      steps: buildPipelineSteps({ status: 'preprocessing', executionTrace: [] }),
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
    if (!job || job.status !== 'completed') throw new Error('Completed lecture PDF is unavailable')
    savePdf(createMockPdf(job.title), `${job.title}.pdf`)
    return
  }
  const response = await fetch(`${API_BASE_URL}/sessions/${encodeURIComponent(lectureId)}/pdf`, {
    cache: 'no-store',
  })
  if (!response.ok) throw new Error(await parseErrorDetail(response, 'Unable to download lecture PDF'))
  savePdf(await response.blob(), `${lectureId}.pdf`)
}

export async function replaceLecture(lectureId: string, formData: FormData): Promise<UploadLectureResponse> {
  if (USE_MOCK_DATA) {
    await delay(400)
    const previous = mockJobs.find((job) => job.id === lectureId)
    if (!previous) throw new Error('Lecture not found')
    const file = formData.get('file')
    if (!(file instanceof File)) throw new Error('Replacement video is required')
    const now = new Date().toISOString()
    const job: LectureJob = {
      ...previous,
      sourceName: file.name,
      title: file.name.replace(/\.(mp4|mkv|mov|webm)$/i, '').replace(/[-_]+/g, ' '),
      status: 'preprocessing',
      sessionStatus: 'preprocessing',
      conspectStatus: 'pending',
      progress: STAGE_PROGRESS.preprocessing,
      pdfUrl: null,
      error: undefined,
      hitlReason: null,
      executionTrace: [],
      updatedAt: now,
      steps: buildPipelineSteps({ status: 'preprocessing', executionTrace: [] }),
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
    const job: LectureJob = {
      ...previous,
      status: nextStatus,
      sessionStatus: nextStatus === 'compiling' ? 'agent_loop' : 'preprocessing',
      conspectStatus: nextStatus === 'compiling' ? 'compiling' : 'pending',
      isInterrupted: false,
      pendingNodes: [],
      hitlReason: null,
      progress: STAGE_PROGRESS[nextStatus],
      pdfUrl: null,
      error: undefined,
      updatedAt: now,
      steps: buildPipelineSteps({
        status: nextStatus,
        executionTrace: nextStatus === 'compiling' ? previous.executionTrace : [],
      }),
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

export interface SessionStreamHandlers {
  onEvent: (event: StreamEventDto) => void
  onError?: (message: string) => void
  onClose?: (clean: boolean) => void
}

export function subscribeToSessionEvents(
  sessionId: string,
  handlers: SessionStreamHandlers,
): () => void {
  if (USE_MOCK_DATA) {
    let closed = false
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
        handlers.onClose?.(true)
      }
    }, 1800)

    return () => {
      closed = true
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

  socket.onmessage = (messageEvent) => {
    try {
      const parsed = JSON.parse(String(messageEvent.data)) as StreamEventDto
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
      handlers.onClose?.(closeEvent.code === 1000)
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

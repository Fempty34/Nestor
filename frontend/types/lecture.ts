export type SessionStatus =
  | 'pending'
  | 'preprocessing'
  | 'agent_loop'
  | 'hitl_pause'
  | 'completed'
  | 'failed'

export type ConspectStatus =
  | 'pending'
  | 'drafting'
  | 'critiquing'
  | 'compiling'
  | 'patching'
  | 'completed'
  | 'failed'

export type LectureStatus =
  | 'pending'
  | 'preprocessing'
  | 'drafting'
  | 'critic'
  | 'compiling'
  | 'patching'
  | 'hitl_pause'
  | 'completed'
  | 'failed'

export type PipelineStepId =
  | 'preprocessing'
  | 'drafting'
  | 'critic'
  | 'compiling'
  | 'patching'
  | 'hitl_pause'

export type PipelineStepStatus =
  | 'pending'
  | 'processing'
  | 'hitl_pause'
  | 'completed'
  | 'failed'

export type CritiqueSeverity = 'error' | 'warning'

export type LatexErrorKind =
  | 'syntax'
  | 'undefined_control_sequence'
  | 'missing_delimiter'
  | 'package_not_found'
  | 'fatal'
  | 'unknown'

export type WebSocketEventType =
  | 'session_status'
  | 'agent_state'
  | 'compiler_log'
  | 'draft_latex_snapshot'
  | 'error'
  | 'pong'

export interface Course {
  id: string
  name: string
}

export interface PipelineStep {
  id: PipelineStepId
  label: string
  status: PipelineStepStatus
  progress: number
  detail?: string
}

export interface LatexErrorDto {
  message: string
  line: number | null
  kind: LatexErrorKind
  context: string | null
}

export interface CritiqueIssueDto {
  block_index: number | null
  line: number | null
  end_line: number | null
  excerpt: string | null
  severity: CritiqueSeverity
  category: string
  description: string
  suggestion: string | null
}

export interface CritiqueReportDto {
  accepted: boolean
  summary: string
  issues: CritiqueIssueDto[]
}

export interface AmbiguousMathSectionDto {
  block_index: number
  time_range: string
  confidence: number
  has_formula: boolean
  board_content: string
  lector_speech: string
  reason: string
  related_issues: CritiqueIssueDto[]
}

export interface HumanOverrideRecordDto {
  approved: boolean
  edited_tex_applied: boolean
  block_indices_overridden: number[]
  critique_overridden: boolean
  comment: string | null
  timestamp: string
}

export interface DTCBlockOverrideDto {
  block_index: number
  board_content?: string | null
  lector_speech?: string | null
  confidence?: number | null
  has_formula?: boolean | null
}

export interface SessionOverrideRequestDto {
  approved?: boolean
  resume?: boolean
  edited_tex?: string | null
  block_overrides?: DTCBlockOverrideDto[]
  approve_critique?: boolean
  critique_override?: CritiqueReportDto | null
  human_notes?: string | null
  state_updates?: Record<string, unknown> | null
  as_node?: string | null
  recompile?: boolean
  reason?: string | null
  max_draft_attempts?: number
  max_patch_attempts?: number
}

export interface SessionDetailResponseDto {
  session_id: string
  thread_id: string
  status: SessionStatus
  conspect_status: ConspectStatus | null
  is_interrupted: boolean
  pending_nodes: string[]
  hitl_reason: string | null
  draft_tex: string | null
  critique: CritiqueReportDto | null
  ambiguous_sections: AmbiguousMathSectionDto[]
  compiler_errors: LatexErrorDto[]
  execution_trace: string[]
  human_notes: string | null
  human_overrides: HumanOverrideRecordDto[]
  has_pdf: boolean
  error_message: string | null
  created_at: string
  updated_at: string
  started_at: string | null
  completed_at: string | null
  // Optional metadata fields when provided by an extended /api/v1 lecture wrapper
  title?: string | null
  course_id?: string | null
  source_name?: string | null
  pdf_url?: string | null
}

export interface SessionStatusEventDto {
  type: 'session_status'
  session_id: string
  status: SessionStatus
  previous_status: SessionStatus | null
  conspect_status: ConspectStatus | null
  reason: string | null
  hitl_reason: string | null
  pending_nodes: string[]
  error_message: string | null
  has_pdf: boolean
  execution_trace: string[]
  timestamp: string
}

export interface AgentStateEventDto {
  type: 'agent_state'
  session_id: string
  thread_id: string
  node: string
  conspect_status: ConspectStatus | null
  draft_attempts: number | null
  max_draft_attempts?: number | null
  patch_attempts: number | null
  max_patch_attempts?: number | null
  critique_accepted: boolean | null
  critique_summary: string | null
  critique_issues_count: number | null
  step_progress?: number | null
  progress_detail?: string | null
  error_message: string | null
  execution_trace: string[]
  timestamp: string
}

export interface StageProgressEventDto {
  type: 'stage_progress'
  session_id: string
  stage: string
  step_progress: number
  detail?: string | null
  batch_index?: number | null
  total_batches?: number | null
  timestamp: string
}

export interface CompilerLogEventDto {
  type: 'compiler_log'
  session_id: string
  node: string
  success: boolean
  log: string
  errors: LatexErrorDto[]
  output_filename: string
  timestamp: string
}

export interface DraftLatexSnapshotEventDto {
  type: 'draft_latex_snapshot'
  session_id: string
  node: string
  draft_tex: string
  line_count: number
  draft_attempts: number | null
  patch_attempts: number | null
  timestamp: string
}

export interface WebSocketErrorEventDto {
  type: 'error'
  session_id: string | null
  code: string
  detail: string
  timestamp: string
}

export interface WebSocketPongEventDto {
  type: 'pong'
  timestamp: string
}

export type StreamEventDto =
  | SessionStatusEventDto
  | AgentStateEventDto
  | StageProgressEventDto
  | CompilerLogEventDto
  | DraftLatexSnapshotEventDto
  | WebSocketErrorEventDto
  | WebSocketPongEventDto

export type AgentActivityKind =
  | 'session_status'
  | 'agent_state'
  | 'compiler_log'
  | 'draft_latex_snapshot'
  | 'error'

export type AgentActivitySeverity = 'info' | 'success' | 'warning' | 'error'

export interface AgentActivityEntry {
  id: string
  timestamp: string
  kind: AgentActivityKind
  stage: string
  message: string
  detail?: string
  severity: AgentActivitySeverity
}

export interface LectureJob {
  id: string
  threadId?: string
  title: string
  courseId: string
  sourceName: string
  status: LectureStatus
  sessionStatus?: SessionStatus
  conspectStatus?: ConspectStatus | null
  isInterrupted?: boolean
  pendingNodes?: string[]
  hitlReason?: string | null
  draftTex?: string | null
  critique?: CritiqueReportDto | null
  ambiguousSections?: AmbiguousMathSectionDto[]
  compilerErrors?: LatexErrorDto[]
  executionTrace?: string[]
  humanNotes?: string | null
  humanOverrides?: HumanOverrideRecordDto[]
  hasPdf?: boolean
  progress: number
  createdAt: string
  updatedAt: string
  startedAt?: string | null
  completedAt?: string | null
  steps: PipelineStep[]
  activityLog: AgentActivityEntry[]
  error?: string
  pdfUrl: string | null
}

export interface UploadLecturePayload {
  courseId: string
  file: File
}

export type ReviewDecision = 'pending' | 'accepted' | 'overridden'

export interface HitlSubmissionInput {
  approved?: boolean
  editedTex?: string | null
  blockOverrides?: DTCBlockOverrideDto[]
  approveCritique?: boolean
  critiqueOverride?: CritiqueReportDto | null
  humanNotes?: string | null
  recompile?: boolean
  reason?: string | null
}

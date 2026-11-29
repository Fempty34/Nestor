export type AdminLogLevel = 'DEBUG' | 'INFO' | 'WARNING' | 'ERROR' | 'CRITICAL'

export interface AdminLogEntry {
  timestamp: string
  level: string
  logger: string
  request_id: string
  message: string
  exception: string | null
}

export interface AdminLogsResponse {
  items: AdminLogEntry[]
  total: number
  limit: number
  offset: number
  has_more: boolean
  buffer_capacity: number
}

export interface AdminLogsQuery {
  level?: string
  logger?: string
  request_id?: string
  search?: string
  limit?: number
  offset?: number
  order?: 'asc' | 'desc'
}

export interface AdminLogStreamEvent {
  type: 'log'
  timestamp: string
  level: string
  logger: string
  request_id: string
  message: string
  exception: string | null
}

export interface StageDurationStats {
  preprocessing_seconds: number | null
  conspect_seconds: number | null
  compile_seconds: number | null
}

export interface ErrorBreakdownItem {
  category: string
  count: number
}

export interface CourseDistributionItem {
  course_id: string | null
  course_name: string
  total_sessions: number
  completed_sessions: number
  failed_sessions: number
  paused_sessions: number
}

export interface AdminStatsResponse {
  total_sessions: number
  completed_sessions: number
  failed_sessions: number
  paused_sessions: number
  pending_sessions: number
  active_sessions: number
  success_rate: number
  stage_durations: StageDurationStats
  error_breakdown: ErrorBreakdownItem[]
  course_distribution: CourseDistributionItem[]
}

export type PipelineMode = 'production' | 'demo'

export interface RuntimeConfig {
  pipeline_mode: PipelineMode
  log_level: AdminLogLevel
  hitl_pause_after_preprocessing: boolean
  hitl_pause_on_low_confidence: boolean
  hitl_pause_before_compile_on_ambiguous_math: boolean
  hitl_confidence_threshold: number
  hitl_pause_on_unresolved_critique: boolean
  hitl_pause_before_completion: boolean
  llm_drafting_model: string | null
  llm_drafting_temperature: number
  llm_critic_model: string | null
  llm_critic_temperature: number
  llm_patcher_model: string | null
  llm_patcher_temperature: number
  multimodal_model: string | null
  fps: number
  segment_duration: number
}

export type RuntimeConfigUpdate = Partial<RuntimeConfig>

export interface MaskedSecretsSnapshot {
  admin_token: string | null
  database_url: string | null
  gemini_api_key: string | null
  openrouter_api_key: string | null
  langfuse_public_key: string | null
  langfuse_secret_key: string | null
}

export interface AdminConfigResponse {
  config: RuntimeConfig
  overrides: Record<string, unknown>
  whitelist: string[]
  secrets: MaskedSecretsSnapshot
}

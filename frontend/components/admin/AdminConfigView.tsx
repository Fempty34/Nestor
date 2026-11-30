'use client'

import { useCallback, useEffect, useMemo, useState } from 'react'
import { CheckCircle2, Lock, RotateCcw, Save, ShieldCheck } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { cn } from '@/lib/utils'
import type {
  AdminConfigResponse,
  AdminLogLevel,
  PipelineMode,
  RuntimeConfig,
  RuntimeConfigUpdate,
} from '@/types/admin'

interface AdminConfigViewProps {
  configResponse: AdminConfigResponse | null
  loading: boolean
  saving: boolean
  error: string | null
  onSave: (patch: RuntimeConfigUpdate) => Promise<void>
  onRefresh: () => void
}

type ValidationErrors = Partial<Record<keyof RuntimeConfig, string>>

const LOG_LEVEL_OPTIONS: AdminLogLevel[] = ['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL']
const PIPELINE_MODES: PipelineMode[] = ['production', 'demo']

const HITL_FLAGS: ReadonlyArray<{
  key:
    | 'hitl_pause_after_preprocessing'
    | 'hitl_pause_on_low_confidence'
    | 'hitl_pause_before_compile_on_ambiguous_math'
    | 'hitl_pause_on_unresolved_critique'
    | 'hitl_pause_before_completion'
  label: string
  description: string
}> = [
  {
    key: 'hitl_pause_after_preprocessing',
    label: 'Pause after preprocessing',
    description: 'Pause in HITL_PAUSE immediately after video/audio extraction.',
  },
  {
    key: 'hitl_pause_on_low_confidence',
    label: 'Pause on low confidence',
    description: 'Pause when any DTC block confidence falls below threshold.',
  },
  {
    key: 'hitl_pause_before_compile_on_ambiguous_math',
    label: 'Pause before compile on ambiguous math',
    description: 'Require human review before compilation when math is ambiguous.',
  },
  {
    key: 'hitl_pause_on_unresolved_critique',
    label: 'Pause on unresolved critique',
    description: 'Pause if drafting budget is exhausted without Critic approval.',
  },
  {
    key: 'hitl_pause_before_completion',
    label: 'Pause before completion',
    description: 'Always pause after LaTeX compilation for final human sign-off.',
  },
]

const SECRET_LABELS: ReadonlyArray<{
  key: keyof AdminConfigResponse['secrets']
  envName: string
}> = [
  { key: 'admin_token', envName: 'NESTOR_WEB_ADMIN_TOKEN' },
  { key: 'database_url', envName: 'DATABASE_URL' },
  { key: 'gemini_api_key', envName: 'GEMINI_API_KEY' },
  { key: 'openrouter_api_key', envName: 'OPENROUTER_API_KEY' },
  { key: 'langfuse_public_key', envName: 'LANGFUSE_PUBLIC_KEY' },
  { key: 'langfuse_secret_key', envName: 'LANGFUSE_SECRET_KEY' },
]

function validateConfig(draft: RuntimeConfig): ValidationErrors {
  const errors: ValidationErrors = {}
  if (
    Number.isNaN(draft.hitl_confidence_threshold) ||
    draft.hitl_confidence_threshold < 0 ||
    draft.hitl_confidence_threshold > 1
  ) {
    errors.hitl_confidence_threshold = 'Must be between 0.0 and 1.0.'
  }

  const tempFields: Array<
    'llm_drafting_temperature' | 'llm_critic_temperature' | 'llm_patcher_temperature'
  > = ['llm_drafting_temperature', 'llm_critic_temperature', 'llm_patcher_temperature']

  for (const field of tempFields) {
    const val = draft[field]
    if (Number.isNaN(val) || val < 0 || val > 2) {
      errors[field] = 'Must be between 0.0 and 2.0.'
    }
  }

  if (Number.isNaN(draft.fps) || draft.fps <= 0 || draft.fps > 30) {
    errors.fps = 'Must be > 0 and <= 30.'
  }

  if (
    Number.isNaN(draft.segment_duration) ||
    draft.segment_duration <= 0 ||
    draft.segment_duration > 3600
  ) {
    errors.segment_duration = 'Must be > 0 and <= 3600 seconds.'
  }

  return errors
}

export function AdminConfigView({
  configResponse,
  loading,
  saving,
  error,
  onSave,
  onRefresh,
}: AdminConfigViewProps) {
  const [draft, setDraft] = useState<RuntimeConfig | null>(null)
  const [savedNotice, setSavedNotice] = useState<string | null>(null)

  useEffect(() => {
    if (configResponse?.config) {
      setDraft({ ...configResponse.config })
    }
  }, [configResponse])

  const validationErrors = useMemo(() => {
    if (!draft) return {}
    return validateConfig(draft)
  }, [draft])

  const changedPatch = useMemo<RuntimeConfigUpdate>(() => {
    if (!draft || !configResponse?.config) return {}
    const base = configResponse.config
    const patch: RuntimeConfigUpdate = {}
    ;(Object.keys(draft) as Array<keyof RuntimeConfig>).forEach((key) => {
      if (!Object.is(draft[key], base[key])) {
        Object.assign(patch, { [key]: draft[key] })
      }
    })
    return patch
  }, [draft, configResponse])

  const changedKeys = Object.keys(changedPatch) as Array<keyof RuntimeConfig>
  const isDirty = changedKeys.length > 0
  const hasValidationErrors = changedKeys.some((key) => Boolean(validationErrors[key]))

  const handleReset = useCallback(() => {
    if (configResponse?.config) {
      setDraft({ ...configResponse.config })
      setSavedNotice(null)
    }
  }, [configResponse])

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!draft || hasValidationErrors || !isDirty) return
    setSavedNotice(null)
    await onSave(changedPatch)
    setSavedNotice(`Saved ${changedKeys.length} runtime setting(s).`)
  }

  if (loading && !draft) {
    return (
      <div className="grid gap-4">
        <div className="h-48 animate-pulse rounded-xl border border-white/10 bg-white/[0.02]" />
        <div className="h-48 animate-pulse rounded-xl border border-white/10 bg-white/[0.02]" />
      </div>
    )
  }

  if (!draft || !configResponse) {
    return error ? (
      <div
        role="alert"
        className="flex items-center justify-between rounded-lg border border-destructive/30 bg-destructive/10 px-4 py-3 text-xs text-red-200"
      >
        <span>{error}</span>
        <Button type="button" size="xs" variant="outline" onClick={onRefresh}>
          Retry
        </Button>
      </div>
    ) : null
  }

  return (
    <form onSubmit={(e) => void handleSubmit(e)} className="flex flex-col gap-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-medium">Runtime Configuration Editor</h2>
          <p className="mt-0.5 text-xs text-muted-foreground">
            Safely update whitelisted runtime settings without restarting the backend.
          </p>
        </div>

        <div className="flex items-center gap-2">
          {isDirty && (
            <Badge variant="outline" className="border-warning/40 bg-warning/10 text-amber-200">
              {changedKeys.length} unsaved change{changedKeys.length === 1 ? '' : 's'}
            </Badge>
          )}
          <Button
            type="button"
            variant="ghost"
            size="sm"
            disabled={!isDirty || saving}
            onClick={handleReset}
            className="h-8 gap-1.5 text-xs"
          >
            <RotateCcw className="size-3.5" />
            Reset
          </Button>
          <Button
            type="submit"
            size="sm"
            disabled={!isDirty || hasValidationErrors || saving}
            className="h-8 gap-1.5 text-xs"
          >
            <Save className="size-3.5" />
            {saving ? 'Saving…' : 'Save Changes'}
          </Button>
        </div>
      </div>

      {savedNotice && (
        <div
          role="status"
          className="flex items-center gap-2 rounded-lg border border-success/30 bg-success/10 px-3 py-2 text-xs text-emerald-200"
        >
          <CheckCircle2 className="size-4 shrink-0 text-success" />
          <span>{savedNotice}</span>
        </div>
      )}

      {error && (
        <div
          role="alert"
          className="rounded-lg border border-destructive/30 bg-destructive/10 px-3 py-2 text-xs text-red-200"
        >
          {error}
        </div>
      )}

      {/* Core & Mode Settings */}
      <section className="rounded-xl border border-white/10 bg-[#111113] p-4">
        <h3 className="mb-4 text-xs font-medium uppercase tracking-wider text-muted-foreground">
          Execution &amp; Logging
        </h3>
        <div className="grid gap-4 sm:grid-cols-3">
          <div className="flex flex-col gap-1.5">
            <Label htmlFor="cfg-pipeline-mode" className="text-xs">
              Pipeline Mode
            </Label>
            <select
              id="cfg-pipeline-mode"
              value={draft.pipeline_mode}
              onChange={(e) =>
                setDraft({ ...draft, pipeline_mode: e.target.value as PipelineMode })
              }
              className="h-9 rounded-md border border-input bg-[#09090b] px-3 text-xs text-foreground focus:outline-none focus:ring-2 focus:ring-ring"
            >
              {PIPELINE_MODES.map((mode) => (
                <option key={mode} value={mode}>
                  {mode}
                </option>
              ))}
            </select>
          </div>

          <div className="flex flex-col gap-1.5">
            <Label htmlFor="cfg-log-level" className="text-xs">
              Log Level
            </Label>
            <select
              id="cfg-log-level"
              value={draft.log_level}
              onChange={(e) =>
                setDraft({ ...draft, log_level: e.target.value as AdminLogLevel })
              }
              className="h-9 rounded-md border border-input bg-[#09090b] px-3 text-xs text-foreground focus:outline-none focus:ring-2 focus:ring-ring"
            >
              {LOG_LEVEL_OPTIONS.map((lvl) => (
                <option key={lvl} value={lvl}>
                  {lvl}
                </option>
              ))}
            </select>
          </div>

          <div className="flex flex-col gap-1.5">
            <Label htmlFor="cfg-hitl-threshold" className="text-xs">
              HITL Confidence Threshold (0–1)
            </Label>
            <Input
              id="cfg-hitl-threshold"
              type="number"
              step="0.05"
              min="0"
              max="1"
              value={Number.isNaN(draft.hitl_confidence_threshold) ? '' : draft.hitl_confidence_threshold}
              onChange={(e) =>
                setDraft({
                  ...draft,
                  hitl_confidence_threshold:
                    e.target.value === '' ? Number.NaN : Number(e.target.value),
                })
              }
              className="h-9 font-mono text-xs"
            />
            {validationErrors.hitl_confidence_threshold && (
              <span className="text-[11px] text-destructive">
                {validationErrors.hitl_confidence_threshold}
              </span>
            )}
          </div>
        </div>
      </section>

      {/* HITL Checkpoints */}
      <section className="rounded-xl border border-white/10 bg-[#111113] p-4">
        <h3 className="mb-3 text-xs font-medium uppercase tracking-wider text-muted-foreground">
          Human-in-the-Loop Checkpoints
        </h3>
        <div className="grid gap-3 sm:grid-cols-2">
          {HITL_FLAGS.map((flag) => (
            <label
              key={flag.key}
              className={cn(
                'flex cursor-pointer items-start gap-3 rounded-lg border p-3 transition-colors',
                draft[flag.key]
                  ? 'border-primary/40 bg-primary/5'
                  : 'border-white/[0.06] bg-white/[0.02] hover:bg-white/[0.04]',
              )}
            >
              <input
                type="checkbox"
                checked={draft[flag.key]}
                onChange={(e) => setDraft({ ...draft, [flag.key]: e.target.checked })}
                className="mt-0.5 size-4 rounded border-white/20 accent-[#1e88e5]"
              />
              <div className="flex flex-col gap-0.5">
                <span className="text-xs font-medium text-zinc-100">{flag.label}</span>
                <span className="text-[11px] text-muted-foreground">{flag.description}</span>
              </div>
            </label>
          ))}
        </div>
      </section>

      {/* LLM & Media Settings */}
      <section className="rounded-xl border border-white/10 bg-[#111113] p-4">
        <h3 className="mb-4 text-xs font-medium uppercase tracking-wider text-muted-foreground">
          LLM Overrides &amp; Media Preprocessing
        </h3>
        <div className="grid gap-4 sm:grid-cols-2">
          <div className="flex flex-col gap-1.5">
            <Label htmlFor="cfg-draft-model" className="text-xs">
              Drafting Model
            </Label>
            <Input
              id="cfg-draft-model"
              value={draft.llm_drafting_model ?? ''}
              placeholder="Default from env"
              onChange={(e) =>
                setDraft({ ...draft, llm_drafting_model: e.target.value.trim() || null })
              }
              className="h-9 font-mono text-xs"
            />
          </div>
          <div className="flex flex-col gap-1.5">
            <Label htmlFor="cfg-draft-temp" className="text-xs">
              Drafting Temperature (0–2)
            </Label>
            <Input
              id="cfg-draft-temp"
              type="number"
              step="0.1"
              min="0"
              max="2"
              value={Number.isNaN(draft.llm_drafting_temperature) ? '' : draft.llm_drafting_temperature}
              onChange={(e) =>
                setDraft({
                  ...draft,
                  llm_drafting_temperature:
                    e.target.value === '' ? Number.NaN : Number(e.target.value),
                })
              }
              className="h-9 font-mono text-xs"
            />
            {validationErrors.llm_drafting_temperature && (
              <span className="text-[11px] text-destructive">
                {validationErrors.llm_drafting_temperature}
              </span>
            )}
          </div>

          <div className="flex flex-col gap-1.5">
            <Label htmlFor="cfg-critic-model" className="text-xs">
              Critic Model
            </Label>
            <Input
              id="cfg-critic-model"
              value={draft.llm_critic_model ?? ''}
              placeholder="Default from env"
              onChange={(e) =>
                setDraft({ ...draft, llm_critic_model: e.target.value.trim() || null })
              }
              className="h-9 font-mono text-xs"
            />
          </div>
          <div className="flex flex-col gap-1.5">
            <Label htmlFor="cfg-critic-temp" className="text-xs">
              Critic Temperature (0–2)
            </Label>
            <Input
              id="cfg-critic-temp"
              type="number"
              step="0.1"
              min="0"
              max="2"
              value={Number.isNaN(draft.llm_critic_temperature) ? '' : draft.llm_critic_temperature}
              onChange={(e) =>
                setDraft({
                  ...draft,
                  llm_critic_temperature:
                    e.target.value === '' ? Number.NaN : Number(e.target.value),
                })
              }
              className="h-9 font-mono text-xs"
            />
            {validationErrors.llm_critic_temperature && (
              <span className="text-[11px] text-destructive">
                {validationErrors.llm_critic_temperature}
              </span>
            )}
          </div>

          <div className="flex flex-col gap-1.5">
            <Label htmlFor="cfg-patcher-model" className="text-xs">
              Patcher Model
            </Label>
            <Input
              id="cfg-patcher-model"
              value={draft.llm_patcher_model ?? ''}
              placeholder="Default from env"
              onChange={(e) =>
                setDraft({ ...draft, llm_patcher_model: e.target.value.trim() || null })
              }
              className="h-9 font-mono text-xs"
            />
          </div>
          <div className="flex flex-col gap-1.5">
            <Label htmlFor="cfg-patcher-temp" className="text-xs">
              Patcher Temperature (0–2)
            </Label>
            <Input
              id="cfg-patcher-temp"
              type="number"
              step="0.1"
              min="0"
              max="2"
              value={Number.isNaN(draft.llm_patcher_temperature) ? '' : draft.llm_patcher_temperature}
              onChange={(e) =>
                setDraft({
                  ...draft,
                  llm_patcher_temperature:
                    e.target.value === '' ? Number.NaN : Number(e.target.value),
                })
              }
              className="h-9 font-mono text-xs"
            />
            {validationErrors.llm_patcher_temperature && (
              <span className="text-[11px] text-destructive">
                {validationErrors.llm_patcher_temperature}
              </span>
            )}
          </div>

          <div className="flex flex-col gap-1.5">
            <Label htmlFor="cfg-multimodal-model" className="text-xs">
              Multimodal Model
            </Label>
            <Input
              id="cfg-multimodal-model"
              value={draft.multimodal_model ?? ''}
              placeholder="Default from env"
              onChange={(e) =>
                setDraft({ ...draft, multimodal_model: e.target.value.trim() || null })
              }
              className="h-9 font-mono text-xs"
            />
          </div>
          <div className="grid grid-cols-2 gap-3">
            <div className="flex flex-col gap-1.5">
              <Label htmlFor="cfg-fps" className="text-xs">
                Video FPS (0–30]
              </Label>
              <Input
                id="cfg-fps"
                type="number"
                step="any"
                min="0.01"
                max="30"
                value={Number.isNaN(draft.fps) ? '' : draft.fps}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    fps: e.target.value === '' ? Number.NaN : Number(e.target.value),
                  })
                }
                className="h-9 font-mono text-xs"
              />
              {validationErrors.fps && (
                <span className="text-[11px] text-destructive">{validationErrors.fps}</span>
              )}
            </div>
            <div className="flex flex-col gap-1.5">
              <Label htmlFor="cfg-segment" className="text-xs">
                Segment (s, ≤3600)
              </Label>
              <Input
                id="cfg-segment"
                type="number"
                step="any"
                min="1"
                max="3600"
                value={Number.isNaN(draft.segment_duration) ? '' : draft.segment_duration}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    segment_duration:
                      e.target.value === '' ? Number.NaN : Number(e.target.value),
                  })
                }
                className="h-9 font-mono text-xs"
              />
              {validationErrors.segment_duration && (
                <span className="text-[11px] text-destructive">
                  {validationErrors.segment_duration}
                </span>
              )}
            </div>
          </div>
        </div>
      </section>

      {/* Read-only Masked Environment Secrets Overview */}
      <section className="rounded-xl border border-white/10 bg-[#111113] p-4">
        <div className="mb-3 flex items-center justify-between gap-2">
          <h3 className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-muted-foreground">
            <ShieldCheck className="size-3.5 text-emerald-400" />
            Environment Secrets Overview
          </h3>
          <Badge variant="outline" className="gap-1 border-white/15 text-[11px] text-muted-foreground">
            <Lock className="size-3" />
            Read-only · Masked
          </Badge>
        </div>

        <div className="grid gap-2 sm:grid-cols-2">
          {SECRET_LABELS.map(({ key, envName }) => {
            const val = configResponse.secrets[key]
            return (
              <div
                key={key}
                className="flex items-center justify-between gap-3 rounded-lg border border-white/[0.06] bg-[#09090b] px-3 py-2 text-xs"
              >
                <span className="font-mono text-[11px] text-zinc-400">{envName}</span>
                <span className="font-mono text-[11px] text-zinc-200">
                  {val ?? <span className="text-zinc-500">Not set</span>}
                </span>
              </div>
            )
          })}
        </div>
      </section>
    </form>
  )
}

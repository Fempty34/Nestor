'use client'

import { useRef, useState } from 'react'
import Link from 'next/link'
import {
  Check,
  ChevronDown,
  CircleAlert,
  Clock3,
  Eye,
  FileDown,
  FilePenLine,
  FileVideo2,
  LoaderCircle,
  PauseCircle,
  Play,
  RotateCw,
  Square,
  Terminal,
  Trash2,
} from 'lucide-react'
import { Button, buttonVariants } from '@/components/ui/button'
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { cn } from '@/lib/utils'
import type {
  AgentActivitySeverity,
  Course,
  LectureJob,
  LectureStatus,
  PipelineStepStatus,
} from '@/types/lecture'

type Props = {
  lecture: LectureJob
  course?: Course
  onRetry: (id: string) => Promise<void>
  onReplace: (id: string, file: File) => Promise<void>
  onCancel: (id: string) => Promise<void>
  onDelete: (id: string) => Promise<void>
  onDownload: (id: string) => Promise<void>
  onActionError?: (message: string) => void
}

const statusText: Record<LectureStatus, string> = {
  pending: 'Queued',
  preprocessing: 'Preprocessing',
  drafting: 'Drafting',
  critic: 'Critic',
  compiling: 'Compiling',
  patching: 'Patching',
  hitl_pause: 'HITL Pause',
  completed: 'Completed',
  failed: 'Failed',
}

const ACTIVE_STATUSES: ReadonlySet<LectureStatus> = new Set([
  'pending',
  'preprocessing',
  'drafting',
  'critic',
  'compiling',
  'patching',
])

const severityTextClass: Record<AgentActivitySeverity, string> = {
  info: 'text-zinc-200',
  success: 'text-success',
  warning: 'text-warning',
  error: 'text-destructive',
}

function getStatusBadgeStyle(status: LectureStatus): string {
  switch (status) {
    case 'completed':
      return 'border-success/25 bg-success/10 text-success'
    case 'failed':
      return 'border-destructive/25 bg-destructive/10 text-destructive'
    case 'hitl_pause':
      return 'border-warning/30 bg-warning/10 text-warning'
    case 'pending':
      return 'border-border bg-secondary/50 text-muted-foreground'
    default:
      return 'border-primary/25 bg-primary/10 text-primary'
  }
}

function renderStepIcon(status: PipelineStepStatus) {
  switch (status) {
    case 'completed':
      return <Check className="size-3.5" />
    case 'processing':
      return <LoaderCircle className="size-3.5 animate-spin" />
    case 'hitl_pause':
      return <PauseCircle className="size-3.5" />
    case 'failed':
      return <CircleAlert className="size-3.5" />
    default:
      return <Clock3 className="size-3.5" />
  }
}

function getStepBadgeStyle(status: PipelineStepStatus): string {
  switch (status) {
    case 'completed':
      return 'border-success/30 bg-success/10 text-success'
    case 'processing':
      return 'border-primary/30 bg-primary/10 text-primary'
    case 'hitl_pause':
      return 'border-warning/30 bg-warning/10 text-warning'
    case 'failed':
      return 'border-destructive/30 bg-destructive/10 text-destructive'
    default:
      return 'border-border text-muted-foreground'
  }
}

function formatLogTime(timestamp: string): string {
  const date = new Date(timestamp)
  if (Number.isNaN(date.getTime())) return '--:--:--'
  return date.toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hour12: false,
  })
}

export function PipelineCard({
  lecture,
  course,
  onRetry,
  onReplace,
  onCancel,
  onDelete,
  onDownload,
  onActionError,
}: Props) {
  const fileInput = useRef<HTMLInputElement>(null)
  const [open, setOpen] = useState(false)
  const [logOpen, setLogOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const [stopping, setStopping] = useState(false)
  const [deleting, setDeleting] = useState(false)
  const [deleteDialogOpen, setDeleteDialogOpen] = useState(false)
  const [downloading, setDownloading] = useState(false)
  const [cardError, setCardError] = useState<string | null>(null)

  const isActive = ACTIVE_STATUSES.has(lecture.status)
  const canStop = isActive || lecture.status === 'hitl_pause'
  const isLiveStreaming = isActive && lecture.status !== 'pending'
  const statusStyle = getStatusBadgeStyle(lecture.status)
  const compilerErrors = lecture.compilerErrors ?? []
  const canInspectFailed =
    lecture.status === 'failed' && (Boolean(lecture.draftTex) || compilerErrors.length > 0)

  const reportError = (err: unknown, fallback: string) => {
    const message = err instanceof Error && err.message ? err.message : fallback
    setCardError(message)
    onActionError?.(message)
  }

  const handleRetry = async () => {
    setBusy(true)
    setCardError(null)
    try {
      await onRetry(lecture.id)
    } catch (err) {
      reportError(err, `Could not retry "${lecture.title}".`)
    } finally {
      setBusy(false)
    }
  }

  const handleReplace = async (file?: File) => {
    if (!file) return
    setBusy(true)
    setCardError(null)
    try {
      await onReplace(lecture.id, file)
    } catch (err) {
      reportError(err, `Could not replace source for "${lecture.title}".`)
    } finally {
      setBusy(false)
    }
  }

  const handleDownload = async () => {
    if (lecture.hasPdf === false) {
      const reason =
        lecture.status === 'hitl_pause'
          ? `Compiled PDF is not available yet for "${lecture.title}" — resume after HITL review to compile.`
          : lecture.status === 'failed'
            ? `Compiled PDF is unavailable for "${lecture.title}" because TeX compilation failed.`
            : `Compiled PDF is not available for "${lecture.title}". Open Inspect to review LaTeX or diagnostics.`
      reportError(new Error(reason), reason)
      return
    }
    setDownloading(true)
    setCardError(null)
    try {
      await onDownload(lecture.id)
    } catch (err) {
      reportError(err, `Could not download PDF for "${lecture.title}".`)
    } finally {
      setDownloading(false)
    }
  }

  const handleStop = async () => {
    setStopping(true)
    setCardError(null)
    try {
      await onCancel(lecture.id)
    } catch (err) {
      reportError(err, `Could not stop "${lecture.title}".`)
    } finally {
      setStopping(false)
    }
  }

  const handleDelete = async () => {
    setDeleting(true)
    setCardError(null)
    try {
      await onDelete(lecture.id)
      setDeleteDialogOpen(false)
    } catch (err) {
      setDeleteDialogOpen(false)
      reportError(err, `Could not delete "${lecture.title}".`)
    } finally {
      setDeleting(false)
    }
  }

  return (
    <article
      className={cn(
        'overflow-hidden rounded-lg border bg-card',
        lecture.status === 'failed' && 'border-destructive/25',
        lecture.status === 'hitl_pause' && 'border-warning/30',
      )}
    >
      <div className="flex flex-wrap items-center gap-3 px-4 py-3.5">
        <button
          type="button"
          aria-expanded={open}
          onClick={() => setOpen((value) => !value)}
          className="flex min-w-0 flex-1 items-center gap-3 text-left"
        >
          <ChevronDown
            className={cn('size-4 shrink-0 text-zinc-500 transition-transform', !open && '-rotate-90')}
          />
          <span className="truncate text-[13px] font-medium">{lecture.title}</span>
          <span className="hidden rounded border border-border px-1.5 py-0.5 text-[11px] text-muted-foreground sm:inline">
            {course?.name ?? 'Course'}
          </span>
          {compilerErrors.length > 0 && (
            <span
              className={cn(
                'inline-flex shrink-0 items-center gap-1 rounded border px-1.5 py-0.5 text-[10px] font-medium',
                lecture.status === 'failed'
                  ? 'border-destructive/30 bg-destructive/10 text-red-300'
                  : 'border-warning/30 bg-warning/10 text-amber-200',
              )}
            >
              <CircleAlert className="size-3" />
              {compilerErrors.length} TeX error{compilerErrors.length === 1 ? '' : 's'}
            </span>
          )}
          <span
            className={cn(
              'ml-auto inline-flex shrink-0 items-center gap-1.5 rounded-full border px-2 py-0.5 text-[11px] font-medium',
              statusStyle,
            )}
          >
            {isLiveStreaming ? (
              <LoaderCircle className="size-3 animate-spin" />
            ) : lecture.status === 'failed' ? (
              <CircleAlert className="size-3" />
            ) : lecture.status === 'hitl_pause' ? (
              <PauseCircle className="size-3" />
            ) : lecture.status === 'pending' ? (
              <Clock3 className="size-3" />
            ) : (
              <Check className="size-3" />
            )}
            {statusText[lecture.status]}
          </span>
        </button>

        {(lecture.status === 'hitl_pause' || lecture.status === 'completed' || canInspectFailed) && (
          <Link
            href={`/lectures/${encodeURIComponent(lecture.id)}`}
            className={cn(
              buttonVariants({
                variant: lecture.status === 'hitl_pause' ? 'outline' : 'secondary',
                size: 'sm',
              }),
              'h-8 shrink-0 gap-1.5 text-xs',
              lecture.status === 'hitl_pause' &&
                'border-warning/40 text-amber-100 hover:bg-warning/15',
            )}
          >
            {lecture.status === 'hitl_pause' ? (
              <>
                <FilePenLine className="size-3.5" />
                Review &amp; Edit
              </>
            ) : canInspectFailed ? (
              <>
                <Eye className="size-3.5" />
                Inspect Errors
              </>
            ) : (
              <>
                <Eye className="size-3.5" />
                Inspect
              </>
            )}
          </Link>
        )}

        {lecture.status === 'completed' && (
          <Button
            size="sm"
            variant={lecture.hasPdf === false ? 'outline' : 'default'}
            disabled={downloading || deleting}
            title={
              lecture.hasPdf === false
                ? 'Compiled PDF is unavailable for this session'
                : `Download PDF for ${lecture.title}`
            }
            onClick={() => void handleDownload()}
            className={cn(
              'h-8 shrink-0 gap-1.5 text-xs',
              lecture.hasPdf === false && 'border-dashed text-muted-foreground',
            )}
          >
            {downloading ? (
              <LoaderCircle className="size-4 animate-spin" />
            ) : (
              <FileDown className="size-4" />
            )}
            Download PDF
          </Button>
        )}

        {canStop && (
          <Button
            type="button"
            size="sm"
            variant="outline"
            disabled={stopping || deleting || busy}
            title={`Stop pipeline for ${lecture.title}`}
            aria-label={`Stop pipeline for ${lecture.title}`}
            onClick={() => void handleStop()}
            className="h-8 shrink-0 gap-1.5 border-destructive/30 text-xs text-red-200 hover:bg-destructive/15 hover:text-red-100"
          >
            {stopping ? (
              <LoaderCircle className="size-3.5 animate-spin" />
            ) : (
              <Square className="size-3 fill-current" />
            )}
            Stop Pipeline
          </Button>
        )}

        <Button
          type="button"
          size="icon-sm"
          variant="ghost"
          disabled={deleting || stopping}
          title={`Delete ${lecture.title}`}
          aria-label={`Delete ${lecture.title}`}
          onClick={() => setDeleteDialogOpen(true)}
          className="h-8 w-8 shrink-0 text-muted-foreground hover:bg-destructive/15 hover:text-red-300"
        >
          {deleting ? (
            <LoaderCircle className="size-3.5 animate-spin" />
          ) : (
            <Trash2 className="size-3.5" />
          )}
        </Button>
      </div>

      {cardError && (
        <p
          role="alert"
          className="mx-4 mb-3 rounded-md border border-destructive/30 bg-destructive/10 px-3 py-2 text-xs text-red-200"
        >
          {cardError}
        </p>
      )}

      {(isActive || lecture.status === 'hitl_pause') && (
        <div className="h-1 bg-secondary">
          <div
            className={cn(
              'relative h-full rounded-r-full transition-[width] duration-700',
              lecture.status === 'hitl_pause' ? 'bg-warning' : 'progress-shimmer bg-primary',
            )}
            style={{ width: `${lecture.progress}%` }}
            role="progressbar"
            aria-label={`${lecture.title} ${statusText[lecture.status]}`}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={lecture.progress}
          />
        </div>
      )}

      {open && (
        <div className="border-t px-5 py-4 sm:pl-11">
          <ol className="grid gap-4 sm:grid-cols-3 lg:grid-cols-5">
            {lecture.steps.map((step) => (
              <li key={step.id} className="flex items-center gap-2.5">
                <span
                  className={cn(
                    'flex size-6 shrink-0 items-center justify-center rounded-full border',
                    getStepBadgeStyle(step.status),
                  )}
                >
                  {renderStepIcon(step.status)}
                </span>
                <div className="min-w-0">
                  <p className="truncate text-xs font-medium">{step.label}</p>
                  <p className="truncate text-[11px] capitalize text-muted-foreground">
                    {step.status === 'processing'
                      ? step.detail
                        ? `${step.progress}% · ${step.detail}`
                        : `${step.progress}%`
                      : step.detail
                        ? step.detail
                        : step.status === 'hitl_pause'
                          ? 'Paused'
                          : step.status}
                  </p>
                </div>
              </li>
            ))}
          </ol>

          {lecture.status === 'hitl_pause' && (
            <div className="mt-4 flex flex-col gap-3 rounded-md border border-warning/25 bg-warning/5 p-3 sm:flex-row sm:items-center">
              <p className="flex flex-1 items-start gap-2 text-xs text-amber-200">
                <PauseCircle className="mt-0.5 size-4 shrink-0 text-warning" />
                <span>
                  {lecture.hitlReason || 'Human-in-the-Loop checkpoint requires approval to continue.'}
                </span>
              </p>
              <div className="flex flex-wrap items-center gap-2">
                <Link
                  href={`/lectures/${encodeURIComponent(lecture.id)}`}
                  className={cn(
                    buttonVariants({ variant: 'outline', size: 'sm' }),
                    'h-7 shrink-0 gap-1.5 border-warning/40 text-xs text-amber-100 hover:bg-warning/15',
                  )}
                >
                  <FilePenLine className="size-3.5" />
                  Open HITL Inspector
                </Link>
                <Button
                  size="sm"
                  variant="outline"
                  disabled={busy}
                  onClick={handleRetry}
                  className="h-7 shrink-0 gap-1.5 border-warning/40 text-xs text-amber-100 hover:bg-warning/15"
                >
                  <Play className={cn('size-3.5', busy && 'animate-pulse')} />
                  Approve &amp; Resume
                </Button>
              </div>
            </div>
          )}

          {lecture.status === 'failed' && (
            <div className="mt-4 flex flex-col gap-3 rounded-md border border-destructive/20 bg-destructive/5 p-3 sm:flex-row sm:items-center">
              <p className="flex flex-1 items-start gap-2 text-xs text-red-200">
                <CircleAlert className="mt-0.5 size-4 shrink-0 text-destructive" />
                {lecture.error || 'Processing failed. Try again or replace the source video.'}
              </p>
              <div className="flex flex-wrap gap-2">
                {canInspectFailed && (
                  <Link
                    href={`/lectures/${encodeURIComponent(lecture.id)}`}
                    className={cn(
                      buttonVariants({ variant: 'outline', size: 'sm' }),
                      'h-7 gap-1.5 text-xs',
                    )}
                  >
                    <Eye className="size-3.5" />
                    Inspect LaTeX
                  </Link>
                )}
                <Button
                  size="sm"
                  variant="outline"
                  disabled={busy}
                  onClick={handleRetry}
                  className="h-7 gap-1.5 text-xs"
                >
                  <RotateCw className={cn('size-3.5', busy && 'animate-spin')} />
                  Retry
                </Button>
                <Button
                  size="sm"
                  variant="ghost"
                  disabled={busy}
                  onClick={() => fileInput.current?.click()}
                  className="h-7 gap-1.5 text-xs"
                >
                  <FileVideo2 className="size-3.5" />
                  Replace
                </Button>
                <input
                  ref={fileInput}
                  type="file"
                  accept=".mp4,.mkv,.mov,.webm,video/mp4,video/x-matroska,video/quicktime,video/webm"
                  className="sr-only"
                  aria-label={`Replace source for ${lecture.title}`}
                  onChange={(event) => {
                    void handleReplace(event.target.files?.[0])
                    event.target.value = ''
                  }}
                />
              </div>
            </div>
          )}

          {compilerErrors.length > 0 && (
            <div
              aria-label={`TeX compilation diagnostics for ${lecture.title}`}
              className="mt-3 rounded-md border border-destructive/25 bg-zinc-950/75 p-3"
            >
              <div className="flex items-center justify-between gap-2 text-xs font-medium text-red-200">
                <span className="flex items-center gap-1.5">
                  <CircleAlert className="size-3.5 text-destructive" />
                  TeX Compilation Diagnostics ({compilerErrors.length})
                </span>
                {lecture.status === 'patching' && (
                  <span className="text-[11px] font-normal text-amber-200">
                    Auto-patching in progress…
                  </span>
                )}
              </div>
              <ul className="mt-2 flex flex-col gap-1.5">
                {compilerErrors.map((err, idx) => (
                  <li
                    key={`${err.kind}-${err.line ?? 'x'}-${idx}`}
                    className="rounded border border-destructive/20 bg-destructive/5 px-2.5 py-1.5 text-[11px]"
                  >
                    <div className="flex flex-wrap items-center gap-2 font-mono text-[10px] text-red-300">
                      <span className="uppercase">{err.kind}</span>
                      {err.line !== null && <span>Line {err.line}</span>}
                    </div>
                    <p className="mt-0.5 text-zinc-200">{err.message}</p>
                    {err.context && (
                      <pre className="mt-1 overflow-x-auto font-mono text-[10px] text-zinc-400">
                        {err.context}
                      </pre>
                    )}
                  </li>
                ))}
              </ul>
            </div>
          )}

          <Collapsible open={logOpen} onOpenChange={setLogOpen} className="mt-4">
            <CollapsibleTrigger
              className="flex w-full items-center justify-between rounded-md border border-border/80 bg-secondary/40 px-3 py-2 text-left text-xs transition-colors hover:bg-secondary/70"
            >
              <span className="flex items-center gap-2 font-medium text-zinc-200">
                <Terminal className="size-3.5 text-muted-foreground" />
                Live Agent Activity Log
                {isLiveStreaming && (
                  <span
                    className="inline-block size-1.5 animate-pulse rounded-full bg-primary"
                    title="WebSocket stream active"
                  />
                )}
              </span>
              <span className="flex items-center gap-2 text-[11px] text-muted-foreground">
                <span>
                  {lecture.activityLog.length} event{lecture.activityLog.length === 1 ? '' : 's'}
                </span>
                <ChevronDown
                  className={cn(
                    'size-3.5 transition-transform duration-200',
                    !logOpen && '-rotate-90',
                  )}
                />
              </span>
            </CollapsibleTrigger>
            <CollapsibleContent className="mt-2">
              <div
                aria-label={`Live agent activity log for ${lecture.title}`}
                className="max-h-56 overflow-y-auto rounded-md border border-border/70 bg-zinc-950/75 p-2.5 font-mono text-[11px]"
              >
                {lecture.activityLog.length === 0 ? (
                  <p className="py-2 text-center text-muted-foreground">
                    Waiting for live WebSocket telemetry events…
                  </p>
                ) : (
                  <ul className="flex flex-col gap-1.5">
                    {lecture.activityLog.map((entry) => (
                      <li
                        key={entry.id}
                        className="flex flex-col gap-0.5 rounded px-1.5 py-1 odd:bg-white/[0.02]"
                      >
                        <div className="flex flex-wrap items-baseline gap-2">
                          <span className="shrink-0 text-zinc-500">
                            {formatLogTime(entry.timestamp)}
                          </span>
                          <span className="shrink-0 rounded border border-border/80 bg-secondary/70 px-1.5 py-0.25 text-[10px] uppercase tracking-wide text-zinc-300">
                            {entry.stage}
                          </span>
                          <span className={cn('min-w-0 flex-1', severityTextClass[entry.severity])}>
                            {entry.message}
                          </span>
                        </div>
                        {entry.detail && (
                          <p className="pl-16 text-[10px] text-zinc-400 break-words">
                            {entry.detail}
                          </p>
                        )}
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            </CollapsibleContent>
          </Collapsible>

          <p className="mt-4 truncate font-mono text-[11px] text-muted-foreground">
            {lecture.sourceName}
          </p>
        </div>
      )}

      <Dialog open={deleteDialogOpen} onOpenChange={setDeleteDialogOpen}>
        <DialogContent showCloseButton={!deleting}>
          <DialogHeader>
            <DialogTitle>Delete lecture session?</DialogTitle>
            <DialogDescription>
              This will permanently remove <span className="font-medium text-foreground">{lecture.title}</span> and
              all of its artifacts (uploaded video, LaTeX drafts, compiled PDF, and checkpoints) from the database.
              {canStop && ' The active pipeline will also be stopped immediately.'} This action cannot be undone.
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button
              type="button"
              variant="outline"
              disabled={deleting}
              onClick={() => setDeleteDialogOpen(false)}
            >
              Cancel
            </Button>
            <Button
              type="button"
              variant="destructive"
              disabled={deleting}
              onClick={() => void handleDelete()}
              className="gap-1.5"
            >
              {deleting ? (
                <LoaderCircle className="size-3.5 animate-spin" />
              ) : (
                <Trash2 className="size-3.5" />
              )}
              Delete Permanently
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </article>
  )
}

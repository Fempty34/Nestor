'use client'

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import Link from 'next/link'
import { useRouter } from 'next/navigation'
import {
  ArrowLeft,
  Check,
  CircleAlert,
  Code2,
  Eye,
  FileDown,
  FileText,
  LoaderCircle,
  PauseCircle,
  Play,
  RotateCcw,
  Save,
  ShieldAlert,
  Square,
  Trash2,
  XCircle,
} from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Button, buttonVariants } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { HitlAnnotationsPanel } from '@/components/mvp/HitlAnnotationsPanel'
import { LatexLivePreview } from '@/components/mvp/LatexLivePreview'
import { LatexSourceEditor, type HighlightedLine } from '@/components/mvp/LatexSourceEditor'
import {
  USE_MOCK_DATA,
  applyStreamEvent,
  cancelLecture,
  createMockPdfBlobUrl,
  deleteLecture,
  downloadLecturePdf,
  getLectureSession,
  saveHitlDraft,
  submitHitlReview,
  subscribeToSessionEvents,
} from '@/lib/api-client'
import { cn } from '@/lib/utils'
import type {
  AmbiguousMathSectionDto,
  DTCBlockOverrideDto,
  LectureJob,
  LectureStatus,
  ReviewDecision,
} from '@/types/lecture'

type PreviewMode = 'katex' | 'pdf'

const STATUS_LABELS: Record<LectureStatus, string> = {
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

function statusBadgeClass(status: LectureStatus): string {
  switch (status) {
    case 'completed':
      return 'border-success/30 bg-success/10 text-success'
    case 'hitl_pause':
      return 'border-warning/35 bg-warning/10 text-warning'
    case 'failed':
      return 'border-destructive/30 bg-destructive/10 text-red-300'
    default:
      return 'border-primary/30 bg-primary/10 text-primary'
  }
}

export function HitlReviewWorkspace({ lectureId }: { lectureId: string }) {
  const router = useRouter()
  const [lecture, setLecture] = useState<LectureJob | null>(null)
  const [loading, setLoading] = useState(true)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [actionError, setActionError] = useState<string | null>(null)
  const [actionNotice, setActionNotice] = useState<string | null>(null)

  const [editedTex, setEditedTex] = useState('')
  const [humanNotes, setHumanNotes] = useState('')
  const [previewMode, setPreviewMode] = useState<PreviewMode>('katex')
  const [focusLine, setFocusLine] = useState<{ line: number; seq: number } | null>(null)

  const [issueDecisions, setIssueDecisions] = useState<Record<number, ReviewDecision>>({})
  const [approveCritiqueOverride, setApproveCritiqueOverride] = useState(false)
  const [blockDecisions, setBlockDecisions] = useState<Record<number, ReviewDecision>>({})
  const [blockOverrides, setBlockOverrides] = useState<Record<number, DTCBlockOverrideDto>>({})

  const [submitting, setSubmitting] = useState(false)
  const [savingDraft, setSavingDraft] = useState(false)
  const [stopping, setStopping] = useState(false)
  const [deleting, setDeleting] = useState(false)
  const [deleteDialogOpen, setDeleteDialogOpen] = useState(false)
  const [downloadingPdf, setDownloadingPdf] = useState(false)
  const [mockPdfUrl, setMockPdfUrl] = useState<string | null>(null)
  const [pdfLoadError, setPdfLoadError] = useState(false)

  const syncedDraftRef = useRef<string>('')
  const editedTexRef = useRef<string>('')
  const prevStatusRef = useRef<LectureStatus | null>(null)

  useEffect(() => {
    editedTexRef.current = editedTex
  }, [editedTex])

  const hydrateReviewState = useCallback((job: LectureJob, forceResetTex: boolean) => {
    const serverTex = job.draftTex ?? ''
    if (forceResetTex || editedTexRef.current === syncedDraftRef.current) {
      setEditedTex(serverTex)
      editedTexRef.current = serverTex
    }
    syncedDraftRef.current = serverTex
    if (job.humanNotes !== undefined && job.humanNotes !== null && forceResetTex) {
      setHumanNotes(job.humanNotes)
    }
  }, [])

  const loadSession = useCallback(async (forceResetTex = false) => {
    try {
      const detail = await getLectureSession(lectureId)
      setLecture((prev) =>
        prev
          ? {
              ...detail,
              activityLog: detail.activityLog.length > 0 ? detail.activityLog : prev.activityLog,
            }
          : detail,
      )
      hydrateReviewState(detail, forceResetTex)
      setLoadError(null)
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : 'Unable to load lecture session.')
    } finally {
      setLoading(false)
    }
  }, [hydrateReviewState, lectureId])

  useEffect(() => {
    void loadSession(true)
  }, [loadSession])

  // Keep mock PDF blob URL synchronized when a mock session has a PDF.
  useEffect(() => {
    if (!USE_MOCK_DATA || !lecture?.hasPdf) {
      setMockPdfUrl(null)
      return
    }
    const url = createMockPdfBlobUrl(lecture.title)
    setMockPdfUrl(url)
    return () => {
      URL.revokeObjectURL(url)
    }
  }, [lecture?.hasPdf, lecture?.title])

  // Subscribe to WebSocket updates once loaded while the session is not terminal.
  const lectureIdLoaded = lecture?.id ?? null
  const isTerminal =
    lecture?.status === 'completed' || lecture?.status === 'failed'
  useEffect(() => {
    if (!lectureIdLoaded || isTerminal) {
      return
    }
    const unsubscribe = subscribeToSessionEvents(lectureIdLoaded, {
      onEvent: (event) => {
        setLecture((current) => (current ? applyStreamEvent(current, event) : current))
      },
      onError: (message) => {
        setActionError(message)
      },
    })
    return unsubscribe
  }, [lectureIdLoaded, isTerminal])

  // Refresh full CheckpointInspection when transitioning into hitl_pause or completed.
  const lectureStatus = lecture?.status ?? null
  useEffect(() => {
    if (!lectureStatus) return
    const previous = prevStatusRef.current
    prevStatusRef.current = lectureStatus
    if (
      previous &&
      previous !== lectureStatus &&
      (lectureStatus === 'completed' || lectureStatus === 'hitl_pause')
    ) {
      void loadSession(false)
    }
  }, [lectureStatus, loadSession])

  const isHitlEditable = lecture?.status === 'hitl_pause'
  const isDirty = editedTex !== (lecture?.draftTex ?? '')
  const lineCount = useMemo(() => (editedTex ? editedTex.split('\n').length : 0), [editedTex])

  const highlightedLines = useMemo<HighlightedLine[]>(() => {
    const markers: HighlightedLine[] = []
    for (const issue of lecture?.critique?.issues ?? []) {
      if (issue.line !== null) {
        markers.push({
          line: issue.line,
          severity: issue.severity,
          label: `${issue.category}: ${issue.description}`,
        })
      }
    }
    for (const err of lecture?.compilerErrors ?? []) {
      if (err.line !== null) {
        markers.push({
          line: err.line,
          severity: 'error',
          label: `${err.kind}: ${err.message}`,
        })
      }
    }
    return markers
  }, [lecture?.compilerErrors, lecture?.critique?.issues])

  const handleJumpToLine = useCallback((line: number) => {
    setFocusLine((prev) => ({ line, seq: (prev?.seq ?? 0) + 1 }))
  }, [])

  const handleApplySnippetToLatex = useCallback(
    (searchText: string, replacement: string): boolean => {
      if (!searchText || !editedTex.includes(searchText)) return false
      setEditedTex((current) => current.replace(searchText, replacement))
      return true
    },
    [editedTex],
  )

  const handleAcceptBlock = useCallback((section: AmbiguousMathSectionDto) => {
    setBlockDecisions((prev) => ({ ...prev, [section.block_index]: 'accepted' }))
    setBlockOverrides((prev) => ({
      ...prev,
      [section.block_index]: {
        block_index: section.block_index,
        confidence: 1.0,
      },
    }))
  }, [])

  const handleSaveBlockOverride = useCallback((override: DTCBlockOverrideDto) => {
    setBlockDecisions((prev) => ({ ...prev, [override.block_index]: 'overridden' }))
    setBlockOverrides((prev) => ({ ...prev, [override.block_index]: override }))
  }, [])

  const handleClearBlockAction = useCallback((blockIndex: number) => {
    setBlockDecisions((prev) => {
      const next = { ...prev }
      delete next[blockIndex]
      return next
    })
    setBlockOverrides((prev) => {
      const next = { ...prev }
      delete next[blockIndex]
      return next
    })
  }, [])

  const composeReviewerNotes = useCallback(() => {
    const decisionLines: string[] = []
    const issues = lecture?.critique?.issues ?? []
    issues.forEach((issue, idx) => {
      const decision = issueDecisions[idx]
      if (decision && decision !== 'pending') {
        decisionLines.push(`Critic #${idx + 1} (${issue.category}): ${decision}`)
      }
    })
    const notesParts = [humanNotes.trim(), decisionLines.length > 0 ? decisionLines.join('; ') : '']
      .filter(Boolean)
    return notesParts.length > 0 ? notesParts.join(' | ') : null
  }, [humanNotes, issueDecisions, lecture?.critique?.issues])

  const handleSaveDraft = async () => {
    if (!lecture || !isHitlEditable) return
    setSavingDraft(true)
    setActionError(null)
    setActionNotice(null)
    try {
      const updated = await saveHitlDraft(lecture.id, {
        editedTex,
        blockOverrides: Object.values(blockOverrides),
        approveCritique: approveCritiqueOverride,
        humanNotes: composeReviewerNotes(),
        reason: 'Staged LaTeX and DTC overrides from HITL inspector',
      })
      setLecture(updated)
      syncedDraftRef.current = updated.draftTex ?? editedTex
      setActionNotice('Draft edits and overrides saved to checkpoint.')
    } catch (err) {
      setActionError(err instanceof Error ? err.message : 'Could not save draft edits.')
    } finally {
      setSavingDraft(false)
    }
  }

  const handleApproveAndResume = async () => {
    if (!lecture || !isHitlEditable) return
    setSubmitting(true)
    setActionError(null)
    setActionNotice(null)
    try {
      const updated = await submitHitlReview(lecture.id, {
        approved: true,
        editedTex,
        blockOverrides: Object.values(blockOverrides),
        approveCritique: approveCritiqueOverride,
        humanNotes: composeReviewerNotes(),
        recompile: true,
        reason: 'Approved and resumed from HITL inspection workspace',
      })
      setLecture(updated)
      syncedDraftRef.current = updated.draftTex ?? editedTex
      setActionNotice('LaTeX submitted and LangGraph pipeline resumed.')
    } catch (err) {
      setActionError(err instanceof Error ? err.message : 'Failed to resume LangGraph execution.')
    } finally {
      setSubmitting(false)
    }
  }

  const handleReject = async () => {
    if (!lecture || !isHitlEditable) return
    setSubmitting(true)
    setActionError(null)
    setActionNotice(null)
    try {
      const updated = await submitHitlReview(lecture.id, {
        approved: false,
        humanNotes: composeReviewerNotes(),
        reason: humanNotes.trim() || 'Draft rejected during HITL inspection',
      })
      setLecture(updated)
      setActionNotice('Session marked as rejected.')
    } catch (err) {
      setActionError(err instanceof Error ? err.message : 'Failed to reject session.')
    } finally {
      setSubmitting(false)
    }
  }

  const resolvedPdfUrl = USE_MOCK_DATA ? mockPdfUrl : lecture?.pdfUrl ?? null
  const hasAvailablePdf = Boolean(lecture?.hasPdf || resolvedPdfUrl)

  const handleDownloadPdf = async () => {
    if (!lecture) return
    if (!hasAvailablePdf) {
      const reason =
        lecture.status === 'hitl_pause'
          ? 'Compiled PDF is not available yet — approve and resume execution to compile LaTeX with Tectonic.'
          : lecture.status === 'failed'
            ? 'Compiled PDF is unavailable because Tectonic compilation failed. Inspect the compiler diagnostics below.'
            : lecture.status === 'completed'
              ? 'No compiled PDF artifact is available for this session.'
              : 'Compiled PDF is not available yet — wait for the compilation stage to finish.'
      setActionError(reason)
      return
    }
    setDownloadingPdf(true)
    setActionError(null)
    try {
      await downloadLecturePdf(lecture.id)
    } catch (err) {
      setActionError(err instanceof Error ? err.message : 'Unable to download PDF.')
    } finally {
      setDownloadingPdf(false)
    }
  }

  const canStop = Boolean(lecture && !isTerminal)

  const handleStopPipeline = async () => {
    if (!lecture || isTerminal) return
    setStopping(true)
    setActionError(null)
    setActionNotice(null)
    try {
      const { job } = await cancelLecture(lecture.id)
      setLecture((prev) =>
        prev
          ? {
              ...job,
              activityLog: job.activityLog.length > 0 ? job.activityLog : prev.activityLog,
            }
          : job,
      )
      setActionNotice('Pipeline stopped by user.')
    } catch (err) {
      setActionError(err instanceof Error ? err.message : 'Failed to stop pipeline.')
    } finally {
      setStopping(false)
    }
  }

  const handleDeleteSession = async () => {
    if (!lecture) return
    setDeleting(true)
    setActionError(null)
    try {
      await deleteLecture(lecture.id)
      setDeleteDialogOpen(false)
      router.push('/')
      router.refresh()
    } catch (err) {
      setDeleteDialogOpen(false)
      setActionError(err instanceof Error ? err.message : 'Failed to delete session.')
      setDeleting(false)
    }
  }

  useEffect(() => {
    setPdfLoadError(false)
  }, [resolvedPdfUrl, previewMode])

  const pendingFlagCount =
    (lecture?.critique?.issues?.length ?? 0) + (lecture?.ambiguousSections?.length ?? 0)

  if (loading) {
    return (
      <div className="flex min-h-dvh items-center justify-center bg-[#09090b] text-sm text-muted-foreground">
        <LoaderCircle className="mr-2 size-4 animate-spin" />
        Loading HITL inspection workspace…
      </div>
    )
  }

  if (loadError || !lecture) {
    return (
      <div className="flex min-h-dvh flex-col items-center justify-center gap-4 bg-[#09090b] px-6 text-center">
        <CircleAlert className="size-8 text-destructive" />
        <div>
          <h1 className="text-base font-semibold text-zinc-100">Unable to load lecture session</h1>
          <p className="mt-1 text-xs text-muted-foreground">
            {loadError || `Session '${lectureId}' could not be found.`}
          </p>
        </div>
        <Link href="/" className={cn(buttonVariants({ variant: 'outline', size: 'sm' }))}>
          <ArrowLeft className="size-3.5" />
          Back to Dashboard
        </Link>
      </div>
    )
  }

  return (
    <div className="min-h-dvh bg-[#09090b] text-foreground">
      {/* Top Inspection Bar */}
      <header className="sticky top-0 z-20 border-b border-white/10 bg-[#09090b]/95 backdrop-blur">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex min-w-0 items-center gap-3">
            <Link
              href="/"
              className={cn(
                buttonVariants({ variant: 'ghost', size: 'sm' }),
                'h-8 gap-1.5 px-2 text-xs text-muted-foreground hover:text-foreground',
              )}
            >
              <ArrowLeft className="size-3.5" />
              Dashboard
            </Link>
            <div className="h-4 w-px bg-border" />
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-2">
                <h1 className="truncate text-sm font-semibold tracking-tight text-zinc-100">
                  {lecture.title}
                </h1>
                <Badge variant="outline" className={cn('text-[11px]', statusBadgeClass(lecture.status))}>
                  {lecture.status === 'hitl_pause' && <PauseCircle className="size-3" />}
                  {lecture.status === 'completed' && <Check className="size-3" />}
                  {lecture.status !== 'hitl_pause' &&
                    lecture.status !== 'completed' &&
                    lecture.status !== 'failed' && <LoaderCircle className="size-3 animate-spin" />}
                  {STATUS_LABELS[lecture.status] ?? lecture.status}
                </Badge>
                {pendingFlagCount > 0 && (
                  <Badge variant="outline" className="border-warning/30 bg-warning/10 text-warning text-[11px]">
                    <ShieldAlert className="size-3" />
                    {pendingFlagCount} flag{pendingFlagCount === 1 ? '' : 's'}
                  </Badge>
                )}
              </div>
              <p className="truncate font-mono text-[11px] text-muted-foreground">
                {lecture.sourceName} · session {lecture.id}
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <Button
              type="button"
              size="sm"
              variant="outline"
              disabled={downloadingPdf}
              title={hasAvailablePdf ? 'Download compiled PDF' : 'Compiled PDF is not available yet'}
              onClick={() => void handleDownloadPdf()}
              className={cn(
                'h-8 gap-1.5 text-xs',
                !hasAvailablePdf && 'border-dashed text-muted-foreground',
              )}
            >
              {downloadingPdf ? (
                <LoaderCircle className="size-3.5 animate-spin" />
              ) : (
                <FileDown className="size-3.5" />
              )}
              Download PDF
            </Button>

            {isHitlEditable && (
              <>
                <Button
                  type="button"
                  size="sm"
                  variant="outline"
                  disabled={savingDraft || submitting || stopping || deleting}
                  onClick={() => void handleSaveDraft()}
                  className="h-8 gap-1.5 text-xs"
                >
                  {savingDraft ? (
                    <LoaderCircle className="size-3.5 animate-spin" />
                  ) : (
                    <Save className="size-3.5" />
                  )}
                  Save Draft
                </Button>
                <Button
                  type="button"
                  size="sm"
                  variant="destructive"
                  disabled={submitting || savingDraft || stopping || deleting}
                  onClick={() => void handleReject()}
                  className="h-8 gap-1.5 text-xs"
                >
                  <XCircle className="size-3.5" />
                  Reject
                </Button>
                <Button
                  type="button"
                  size="sm"
                  disabled={submitting || savingDraft || stopping || deleting}
                  onClick={() => void handleApproveAndResume()}
                  className="h-8 gap-1.5 text-xs"
                >
                  {submitting ? (
                    <LoaderCircle className="size-3.5 animate-spin" />
                  ) : (
                    <Play className="size-3.5" />
                  )}
                  Approve &amp; Resume
                </Button>
              </>
            )}

            {canStop && (
              <Button
                type="button"
                size="sm"
                variant="outline"
                disabled={stopping || deleting || submitting || savingDraft}
                onClick={() => void handleStopPipeline()}
                className="h-8 gap-1.5 border-destructive/30 text-xs text-red-200 hover:bg-destructive/15 hover:text-red-100"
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
              className="h-8 w-8 text-muted-foreground hover:bg-destructive/15 hover:text-red-300"
            >
              {deleting ? (
                <LoaderCircle className="size-3.5 animate-spin" />
              ) : (
                <Trash2 className="size-3.5" />
              )}
            </Button>
          </div>
        </div>
      </header>

      <main className="mx-auto flex max-w-[1440px] flex-col gap-5 px-4 py-5 sm:px-6">
        {/* Status / HITL Reason Banner */}
        {lecture.status === 'hitl_pause' && (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-warning/30 bg-warning/10 px-4 py-3 text-xs text-amber-100">
            <div className="flex items-start gap-2.5">
              <PauseCircle className="mt-0.5 size-4 shrink-0 text-warning" />
              <div>
                <p className="font-medium">
                  Human-in-the-Loop Checkpoint
                  {lecture.pendingNodes && lecture.pendingNodes.length > 0
                    ? ` (paused before: ${lecture.pendingNodes.join(', ')})`
                    : ''}
                </p>
                <p className="mt-0.5 text-amber-200/85">
                  {lecture.hitlReason ||
                    'Review Critic annotations and low-confidence DTC blocks below, edit LaTeX on the left, and resume execution.'}
                </p>
              </div>
            </div>
          </div>
        )}

        {lecture.status === 'completed' && (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-success/25 bg-success/10 px-4 py-2.5 text-xs text-emerald-100">
            <div className="flex items-center gap-2">
              <Check className="size-4 text-success" />
              <span>
                Pipeline completed. Inspect the final LaTeX source, KaTeX rendering, Critic report, and compiled PDF below.
              </span>
            </div>
          </div>
        )}

        {lecture.status === 'failed' && (
          <div
            role="alert"
            className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-destructive/30 bg-destructive/10 px-4 py-3 text-xs text-red-100"
          >
            <div className="flex items-start gap-2.5">
              <CircleAlert className="mt-0.5 size-4 shrink-0 text-destructive" />
              <div>
                <p className="font-medium">
                  Pipeline Failed
                  {(lecture.compilerErrors?.length ?? 0) > 0
                    ? ` (${lecture.compilerErrors?.length} LaTeX compilation diagnostic${lecture.compilerErrors?.length === 1 ? '' : 's'})`
                    : ''}
                </p>
                <p className="mt-0.5 text-red-200/90">
                  {lecture.error || 'Compilation or processing failed. Inspect the highlighted LaTeX lines and diagnostics below.'}
                </p>
              </div>
            </div>
          </div>
        )}

        {actionError && (
          <p role="alert" className="rounded-md border border-destructive/30 bg-destructive/10 px-3 py-2 text-xs text-red-200">
            {actionError}
          </p>
        )}

        {actionNotice && (
          <p role="status" className="rounded-md border border-primary/30 bg-primary/10 px-3 py-2 text-xs text-blue-200">
            {actionNotice}
          </p>
        )}

        {/* Split-Pane: Left = Editable LaTeX Source, Right = Live Preview (KaTeX / PDF) */}
        <section
          aria-label="LaTeX source and live preview workspace"
          className="grid grid-cols-1 gap-4 lg:grid-cols-2"
        >
          {/* Left Pane: LaTeX Source Editor */}
          <div className="flex h-[560px] flex-col overflow-hidden rounded-lg border bg-card">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b px-3.5 py-2.5">
              <div className="flex items-center gap-2">
                <Code2 className="size-4 text-primary" />
                <h2 className="text-xs font-semibold text-zinc-100">LaTeX Source</h2>
                <span className="font-mono text-[11px] text-muted-foreground">
                  {lineCount} line{lineCount === 1 ? '' : 's'}
                </span>
                {isDirty && (
                  <Badge variant="outline" className="border-warning/35 bg-warning/10 text-warning text-[10px]">
                    Edited
                  </Badge>
                )}
              </div>
              <div className="flex items-center gap-1.5">
                {isDirty && (
                  <Button
                    type="button"
                    size="xs"
                    variant="ghost"
                    onClick={() => setEditedTex(lecture.draftTex ?? '')}
                    className="text-muted-foreground"
                  >
                    <RotateCcw className="size-3" />
                    Reset
                  </Button>
                )}
              </div>
            </div>

            <LatexSourceEditor
              value={editedTex}
              onChange={setEditedTex}
              readOnly={!isHitlEditable && lecture.status !== 'completed'}
              highlightedLines={highlightedLines}
              focusLine={focusLine}
            />
          </div>

          {/* Right Pane: Live KaTeX Preview / PDF Viewer */}
          <div className="flex h-[560px] flex-col overflow-hidden rounded-lg border bg-card">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b px-3.5 py-2">
              <div className="flex items-center gap-1 rounded-md border border-border bg-secondary/40 p-0.5">
                <button
                  type="button"
                  onClick={() => setPreviewMode('katex')}
                  className={cn(
                    'inline-flex items-center gap-1.5 rounded px-2.5 py-1 text-xs font-medium transition-colors',
                    previewMode === 'katex'
                      ? 'bg-primary text-primary-foreground'
                      : 'text-muted-foreground hover:text-foreground',
                  )}
                >
                  <Eye className="size-3.5" />
                  KaTeX Preview
                </button>
                <button
                  type="button"
                  onClick={() => setPreviewMode('pdf')}
                  className={cn(
                    'inline-flex items-center gap-1.5 rounded px-2.5 py-1 text-xs font-medium transition-colors',
                    previewMode === 'pdf'
                      ? 'bg-primary text-primary-foreground'
                      : 'text-muted-foreground hover:text-foreground',
                  )}
                >
                  <FileText className="size-3.5" />
                  PDF Viewer
                </button>
              </div>
              <span className="text-[11px] text-muted-foreground">
                {previewMode === 'katex'
                  ? 'Live math & theorem rendering'
                  : resolvedPdfUrl
                    ? 'Compiled document.pdf'
                    : 'Awaiting compilation'}
              </span>
            </div>

            <div className="min-h-0 flex-1 overflow-y-auto bg-zinc-950/50">
              {previewMode === 'katex' ? (
                <LatexLivePreview source={editedTex} />
              ) : resolvedPdfUrl && !pdfLoadError ? (
                <iframe
                  title={`Compiled PDF for ${lecture.title}`}
                  src={resolvedPdfUrl}
                  onError={() => setPdfLoadError(true)}
                  className="h-full w-full border-0 bg-zinc-900"
                />
              ) : resolvedPdfUrl && pdfLoadError ? (
                <div className="flex h-full flex-col items-center justify-center gap-3 p-8 text-center">
                  <CircleAlert className="size-7 text-destructive" />
                  <div>
                    <p className="text-xs font-medium text-zinc-200">
                      Unable to render PDF preview
                    </p>
                    <p className="mt-1 max-w-sm text-[11px] text-muted-foreground">
                      The compiled PDF preview failed to load in this frame. You can retry, download the PDF directly, or switch to KaTeX Preview.
                    </p>
                  </div>
                  <div className="flex flex-wrap items-center justify-center gap-2">
                    <Button
                      type="button"
                      size="xs"
                      variant="outline"
                      onClick={() => setPdfLoadError(false)}
                    >
                      <RotateCcw className="size-3" />
                      Retry PDF
                    </Button>
                    <Button
                      type="button"
                      size="xs"
                      variant="outline"
                      onClick={() => setPreviewMode('katex')}
                    >
                      Switch to KaTeX Preview
                    </Button>
                  </div>
                </div>
              ) : (
                <div className="flex h-full flex-col items-center justify-center gap-3 p-8 text-center">
                  <FileText className="size-7 text-muted-foreground" />
                  <div>
                    <p className="text-xs font-medium text-zinc-200">
                      Compiled PDF is not available yet
                    </p>
                    <p className="mt-1 max-w-sm text-[11px] text-muted-foreground">
                      {lecture.status === 'failed'
                        ? 'PDF compilation did not complete because this session failed. Inspect the diagnostics below or switch to KaTeX Preview.'
                        : lecture.status === 'hitl_pause'
                          ? 'This session paused before TeX compilation. Use KaTeX Preview to verify equations now, then click Approve & Resume to compile the PDF.'
                          : lecture.status === 'completed'
                            ? 'No compiled PDF artifact is attached to this session. Use KaTeX Preview to inspect the rendered LaTeX.'
                            : 'Compilation has not completed yet. Use KaTeX Preview to inspect the current LaTeX draft.'}
                    </p>
                  </div>
                  <Button
                    type="button"
                    size="xs"
                    variant="outline"
                    onClick={() => setPreviewMode('katex')}
                  >
                    Switch to KaTeX Preview
                  </Button>
                </div>
              )}
            </div>
          </div>
        </section>

        {/* Critic Agent Annotations, Low-Confidence DTC Flags & Reviewer Notes */}
        <section className="grid grid-cols-1 gap-4 rounded-lg border bg-card p-4 lg:grid-cols-3">
          <div className="lg:col-span-2">
            <HitlAnnotationsPanel
              critique={lecture.critique ?? null}
              ambiguousSections={lecture.ambiguousSections ?? []}
              compilerErrors={lecture.compilerErrors ?? []}
              humanOverrides={lecture.humanOverrides ?? []}
              isEditable={isHitlEditable}
              issueDecisions={issueDecisions}
              onIssueDecision={(issueIdx, decision) =>
                setIssueDecisions((prev) => ({ ...prev, [issueIdx]: decision }))
              }
              approveCritiqueOverride={approveCritiqueOverride}
              onToggleApproveCritique={setApproveCritiqueOverride}
              blockDecisions={blockDecisions}
              blockOverrides={blockOverrides}
              onAcceptBlock={handleAcceptBlock}
              onSaveBlockOverride={handleSaveBlockOverride}
              onClearBlockAction={handleClearBlockAction}
              onJumpToLine={handleJumpToLine}
              onApplySnippetToLatex={isHitlEditable ? handleApplySnippetToLatex : undefined}
            />
          </div>

          <aside className="flex flex-col gap-3 rounded-md border border-border/80 bg-secondary/20 p-3.5">
            <div>
              <h3 className="text-xs font-semibold uppercase tracking-wide text-zinc-200">
                Reviewer Notes &amp; Submission
              </h3>
              <p className="mt-1 text-[11px] text-muted-foreground">
                {isHitlEditable
                  ? 'Stage edits or approve to inject your reviewed LaTeX and DTC overrides into LangGraph state.'
                  : 'Pipeline is not paused; notes and submission are locked.'}
              </p>
            </div>

            <div>
              <label htmlFor="hitl-reviewer-notes" className="mb-1 block text-[11px] font-medium text-zinc-300">
                Human Reviewer Notes
              </label>
              <textarea
                id="hitl-reviewer-notes"
                rows={4}
                disabled={!isHitlEditable}
                value={humanNotes}
                onChange={(event) => setHumanNotes(event.target.value)}
                placeholder="Document formula corrections or why Critic flags were overridden…"
                className="w-full rounded-md border border-input bg-zinc-950/90 px-3 py-2 text-xs text-zinc-100 placeholder:text-zinc-600 outline-none focus:ring-2 focus:ring-ring disabled:opacity-60"
              />
            </div>

            <div className="space-y-1.5 rounded border border-border/70 bg-zinc-950/70 p-2.5 text-[11px] text-zinc-300">
              <div className="flex items-center justify-between">
                <span className="text-muted-foreground">LaTeX draft</span>
                <span className="font-mono">{isDirty ? 'Modified' : 'Unchanged'}</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-muted-foreground">DTC overrides staged</span>
                <span className="font-mono">{Object.keys(blockOverrides).length}</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-muted-foreground">Critique override</span>
                <span className="font-mono">{approveCritiqueOverride ? 'Yes' : 'No'}</span>
              </div>
            </div>

            {isHitlEditable && (
              <div className="mt-auto flex flex-col gap-2 pt-2">
                <Button
                  type="button"
                  size="sm"
                  disabled={submitting || savingDraft}
                  onClick={() => void handleApproveAndResume()}
                  className="w-full gap-1.5 text-xs"
                >
                  {submitting ? (
                    <LoaderCircle className="size-3.5 animate-spin" />
                  ) : (
                    <Play className="size-3.5" />
                  )}
                  Approve &amp; Resume LangGraph
                </Button>
                <Button
                  type="button"
                  size="sm"
                  variant="outline"
                  disabled={savingDraft || submitting}
                  onClick={() => void handleSaveDraft()}
                  className="w-full gap-1.5 text-xs"
                >
                  <Save className="size-3.5" />
                  Stage Edits Without Resuming
                </Button>
              </div>
            )}
          </aside>
        </section>
      </main>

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
              onClick={() => void handleDeleteSession()}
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
    </div>
  )
}

'use client'

import { useState } from 'react'
import {
  AlertTriangle,
  Check,
  CircleAlert,
  Clock,
  FileWarning,
  Pencil,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  X,
} from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { MathSnippet } from '@/components/mvp/LatexLivePreview'
import { cn } from '@/lib/utils'
import type {
  AmbiguousMathSectionDto,
  CritiqueIssueDto,
  CritiqueReportDto,
  DTCBlockOverrideDto,
  HumanOverrideRecordDto,
  LatexErrorDto,
  ReviewDecision,
} from '@/types/lecture'

type Props = {
  critique: CritiqueReportDto | null
  ambiguousSections: AmbiguousMathSectionDto[]
  compilerErrors: LatexErrorDto[]
  humanOverrides: HumanOverrideRecordDto[]
  isEditable: boolean
  issueDecisions: Record<number, ReviewDecision>
  onIssueDecision: (issueIndex: number, decision: ReviewDecision) => void
  approveCritiqueOverride: boolean
  onToggleApproveCritique: (approve: boolean) => void
  blockDecisions: Record<number, ReviewDecision>
  blockOverrides: Record<number, DTCBlockOverrideDto>
  onAcceptBlock: (section: AmbiguousMathSectionDto) => void
  onSaveBlockOverride: (override: DTCBlockOverrideDto) => void
  onClearBlockAction: (blockIndex: number) => void
  onJumpToLine: (line: number) => void
  onApplySnippetToLatex?: (searchText: string, replacement: string) => boolean
}

function decisionBadge(decision: ReviewDecision) {
  if (decision === 'accepted') {
    return (
      <Badge variant="outline" className="border-success/30 bg-success/10 text-success text-[10px]">
        <Check className="size-3" />
        Accepted
      </Badge>
    )
  }
  if (decision === 'overridden') {
    return (
      <Badge variant="outline" className="border-primary/35 bg-primary/10 text-primary text-[10px]">
        <SlidersHorizontal className="size-3" />
        Overridden
      </Badge>
    )
  }
  return (
    <Badge variant="outline" className="border-warning/30 bg-warning/10 text-warning text-[10px]">
      Pending review
    </Badge>
  )
}

function CriticIssueCard({
  issue,
  index,
  decision,
  isEditable,
  onDecision,
  onJumpToLine,
}: {
  issue: CritiqueIssueDto
  index: number
  decision: ReviewDecision
  isEditable: boolean
  onDecision: (decision: ReviewDecision) => void
  onJumpToLine: (line: number) => void
}) {
  const isError = issue.severity === 'error'
  return (
    <div
      className={cn(
        'rounded-md border p-3 text-xs transition-colors',
        decision === 'overridden'
          ? 'border-primary/30 bg-primary/[0.04]'
          : decision === 'accepted'
            ? 'border-success/30 bg-success/[0.04]'
            : isError
              ? 'border-destructive/30 bg-destructive/[0.05]'
              : 'border-warning/30 bg-warning/[0.05]',
      )}
    >
      <div className="flex flex-wrap items-center gap-1.5">
        <Badge
          variant={isError ? 'destructive' : 'outline'}
          className={cn(
            'text-[10px] uppercase tracking-wide',
            !isError && 'border-warning/35 bg-warning/10 text-warning',
          )}
        >
          {issue.severity}
        </Badge>
        <span className="rounded border border-border bg-secondary/70 px-1.5 py-0.5 font-mono text-[10px] text-zinc-300">
          {issue.category}
        </span>
        {issue.block_index !== null && (
          <span className="rounded border border-border px-1.5 py-0.5 text-[10px] text-muted-foreground">
            Block #{issue.block_index}
          </span>
        )}
        {issue.line !== null && (
          <button
            type="button"
            onClick={() => onJumpToLine(issue.line!)}
            className="rounded border border-border/80 bg-zinc-900 px-1.5 py-0.5 font-mono text-[10px] text-primary hover:border-primary/50 hover:bg-primary/10"
          >
            Line {issue.line}
            {issue.end_line && issue.end_line !== issue.line ? `–${issue.end_line}` : ''}
          </button>
        )}
        <div className="ml-auto">{decisionBadge(decision)}</div>
      </div>

      <p className="mt-2 leading-relaxed text-zinc-200">{issue.description}</p>

      {issue.excerpt && (
        <pre className="mt-2 overflow-x-auto rounded border border-border/70 bg-zinc-950/90 px-2.5 py-1.5 font-mono text-[11px] text-zinc-300">
          {issue.excerpt}
        </pre>
      )}

      {issue.suggestion && (
        <p className="mt-2 rounded border border-emerald-500/20 bg-emerald-500/5 px-2.5 py-1.5 text-[11px] text-emerald-200">
          <span className="font-medium text-emerald-300">Suggestion: </span>
          {issue.suggestion}
        </p>
      )}

      {isEditable && (
        <div className="mt-2.5 flex flex-wrap items-center gap-2">
          <Button
            type="button"
            size="xs"
            variant={decision === 'accepted' ? 'default' : 'outline'}
            onClick={() => {
              onDecision(decision === 'accepted' ? 'pending' : 'accepted')
              if (issue.line !== null) onJumpToLine(issue.line)
            }}
            className={cn(
              decision === 'accepted' && 'bg-success text-white hover:bg-success/90',
            )}
          >
            <Check className="size-3" />
            Accept
          </Button>
          <Button
            type="button"
            size="xs"
            variant={decision === 'overridden' ? 'default' : 'outline'}
            onClick={() => onDecision(decision === 'overridden' ? 'pending' : 'overridden')}
          >
            <SlidersHorizontal className="size-3" />
            Override
          </Button>
          <span className="ml-auto font-mono text-[10px] text-muted-foreground">#{index + 1}</span>
        </div>
      )}
    </div>
  )
}

function AmbiguousDtcFlagCard({
  section,
  decision,
  stagedOverride,
  isEditable,
  onAccept,
  onSaveOverride,
  onClear,
  onApplySnippetToLatex,
}: {
  section: AmbiguousMathSectionDto
  decision: ReviewDecision
  stagedOverride?: DTCBlockOverrideDto
  isEditable: boolean
  onAccept: () => void
  onSaveOverride: (override: DTCBlockOverrideDto) => void
  onClear: () => void
  onApplySnippetToLatex?: (searchText: string, replacement: string) => boolean
}) {
  const [editing, setEditing] = useState(false)
  const [boardDraft, setBoardDraft] = useState(stagedOverride?.board_content ?? section.board_content)
  const [speechDraft, setSpeechDraft] = useState(stagedOverride?.lector_speech ?? section.lector_speech)
  const [hasFormulaDraft, setHasFormulaDraft] = useState(
    stagedOverride?.has_formula ?? section.has_formula,
  )
  const [appliedHint, setAppliedHint] = useState<string | null>(null)

  const displayedBoard = stagedOverride?.board_content ?? section.board_content
  const displayedSpeech = stagedOverride?.lector_speech ?? section.lector_speech
  const confidencePct = Number.isFinite(section.confidence)
    ? Math.round(section.confidence * 100)
    : 0

  const openEditor = () => {
    setBoardDraft(stagedOverride?.board_content ?? section.board_content)
    setSpeechDraft(stagedOverride?.lector_speech ?? section.lector_speech)
    setHasFormulaDraft(stagedOverride?.has_formula ?? section.has_formula)
    setEditing(true)
  }

  const handleSave = () => {
    onSaveOverride({
      block_index: section.block_index,
      board_content: boardDraft,
      lector_speech: speechDraft,
      has_formula: hasFormulaDraft,
      confidence: 1.0,
    })
    setEditing(false)
  }

  const handleSyncToLatex = () => {
    if (!onApplySnippetToLatex || !displayedBoard) return
    const replaced = onApplySnippetToLatex(section.board_content, displayedBoard)
    setAppliedHint(
      replaced
        ? 'Updated matching formula in LaTeX editor.'
        : 'Original formula text not found verbatim — edit LaTeX panel directly.',
    )
    window.setTimeout(() => setAppliedHint(null), 3500)
  }

  return (
    <div
      className={cn(
        'rounded-md border p-3 text-xs transition-colors',
        decision === 'overridden'
          ? 'border-primary/35 bg-primary/[0.04]'
          : decision === 'accepted'
            ? 'border-success/30 bg-success/[0.04]'
            : 'border-warning/30 bg-warning/[0.04]',
      )}
    >
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="font-semibold text-zinc-100">DTC Block #{section.block_index}</span>
        <span className="inline-flex items-center gap-1 rounded border border-border bg-secondary/70 px-1.5 py-0.5 font-mono text-[10px] text-zinc-300">
          <Clock className="size-2.5" />
          {section.time_range}
        </span>
        <Badge
          variant="outline"
          className={cn(
            'text-[10px] font-mono',
            confidencePct < 65
              ? 'border-destructive/35 bg-destructive/10 text-red-300'
              : 'border-warning/35 bg-warning/10 text-amber-200',
          )}
        >
          {confidencePct}% conf
        </Badge>
        {section.has_formula && (
          <Badge variant="secondary" className="text-[10px]">
            Formula
          </Badge>
        )}
        <div className="ml-auto">{decisionBadge(decision)}</div>
      </div>

      <p className="mt-1.5 text-[11px] text-amber-200/90">{section.reason}</p>

      {!editing ? (
        <div className="mt-2.5 space-y-2">
          <div className="rounded border border-border/70 bg-zinc-950/85 p-2.5">
            <div className="mb-1 flex items-center justify-between text-[10px] uppercase tracking-wide text-muted-foreground">
              <span>Blackboard Extraction</span>
              {stagedOverride?.board_content && (
                <span className="text-primary">Overridden</span>
              )}
            </div>
            {displayedBoard ? (
              <>
                {section.has_formula && (
                  <div className="mb-2 overflow-x-auto rounded border border-border/40 bg-zinc-900/70 px-2.5 py-1.5 text-zinc-100">
                    <MathSnippet tex={displayedBoard} displayMode />
                  </div>
                )}
                <pre className="overflow-x-auto font-mono text-[11px] text-zinc-300 whitespace-pre-wrap break-words">
                  {displayedBoard}
                </pre>
              </>
            ) : (
              <p className="text-[11px] italic text-muted-foreground">No blackboard content captured.</p>
            )}
          </div>

          {displayedSpeech && (
            <p className="rounded border border-border/60 bg-secondary/40 px-2.5 py-1.5 text-[11px] text-zinc-300">
              <span className="font-medium text-zinc-400">Transcript: </span>
              “{displayedSpeech}”
            </p>
          )}
        </div>
      ) : (
        <div className="mt-2.5 space-y-2.5 rounded border border-primary/30 bg-zinc-950/90 p-2.5">
          <div>
            <label
              htmlFor={`dtc-board-${section.block_index}`}
              className="mb-1 block text-[11px] font-medium text-zinc-300"
            >
              Corrected Blackboard Content (LaTeX / text)
            </label>
            <textarea
              id={`dtc-board-${section.block_index}`}
              rows={3}
              value={boardDraft}
              onChange={(event) => setBoardDraft(event.target.value)}
              className="w-full rounded border border-input bg-zinc-900 px-2.5 py-1.5 font-mono text-[11px] text-zinc-100 outline-none focus:ring-2 focus:ring-ring"
            />
            {hasFormulaDraft && boardDraft.trim() && (
              <div className="mt-1.5 rounded border border-border/60 bg-zinc-900/60 px-2.5 py-1.5 text-zinc-100">
                <MathSnippet tex={boardDraft} displayMode />
              </div>
            )}
          </div>

          <div>
            <label
              htmlFor={`dtc-speech-${section.block_index}`}
              className="mb-1 block text-[11px] font-medium text-zinc-300"
            >
              Corrected Lecturer Speech
            </label>
            <textarea
              id={`dtc-speech-${section.block_index}`}
              rows={2}
              value={speechDraft}
              onChange={(event) => setSpeechDraft(event.target.value)}
              className="w-full rounded border border-input bg-zinc-900 px-2.5 py-1.5 text-[11px] text-zinc-100 outline-none focus:ring-2 focus:ring-ring"
            />
          </div>

          <label className="flex items-center gap-2 text-[11px] text-zinc-300">
            <input
              type="checkbox"
              checked={hasFormulaDraft}
              onChange={(event) => setHasFormulaDraft(event.target.checked)}
              className="size-3.5 rounded border-input accent-primary"
            />
            Block contains mathematical formula
          </label>

          <div className="flex items-center justify-end gap-2">
            <Button type="button" size="xs" variant="ghost" onClick={() => setEditing(false)}>
              <X className="size-3" />
              Cancel
            </Button>
            <Button type="button" size="xs" onClick={handleSave}>
              <Check className="size-3" />
              Save Override
            </Button>
          </div>
        </div>
      )}

      {appliedHint && (
        <p className="mt-2 text-[11px] text-primary">{appliedHint}</p>
      )}

      {isEditable && !editing && (
        <div className="mt-2.5 flex flex-wrap items-center gap-2">
          <Button
            type="button"
            size="xs"
            variant={decision === 'accepted' ? 'default' : 'outline'}
            onClick={() => (decision === 'accepted' ? onClear() : onAccept())}
            className={cn(
              decision === 'accepted' && 'bg-success text-white hover:bg-success/90',
            )}
          >
            <Check className="size-3" />
            Accept
          </Button>
          <Button
            type="button"
            size="xs"
            variant={decision === 'overridden' ? 'default' : 'outline'}
            onClick={openEditor}
          >
            <Pencil className="size-3" />
            Override
          </Button>
          {decision === 'overridden' && stagedOverride?.board_content && onApplySnippetToLatex && (
            <Button type="button" size="xs" variant="ghost" onClick={handleSyncToLatex}>
              <Sparkles className="size-3" />
              Apply to LaTeX
            </Button>
          )}
          {decision !== 'pending' && (
            <Button type="button" size="xs" variant="ghost" onClick={onClear} className="ml-auto text-muted-foreground">
              Reset
            </Button>
          )}
        </div>
      )}
    </div>
  )
}

export function HitlAnnotationsPanel({
  critique,
  ambiguousSections,
  compilerErrors,
  humanOverrides,
  isEditable,
  issueDecisions,
  onIssueDecision,
  approveCritiqueOverride,
  onToggleApproveCritique,
  blockDecisions,
  blockOverrides,
  onAcceptBlock,
  onSaveBlockOverride,
  onClearBlockAction,
  onJumpToLine,
  onApplySnippetToLatex,
}: Props) {
  return (
    <div className="space-y-5">
      {/* Critic Agent Section */}
      <section aria-labelledby="critic-annotations-heading" className="space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <ShieldCheck className="size-4 text-primary" />
            <h3 id="critic-annotations-heading" className="text-xs font-semibold uppercase tracking-wide text-zinc-200">
              Critic Agent Annotations
            </h3>
          </div>
          {critique ? (
            <Badge
              variant="outline"
              className={cn(
                'text-[10px]',
                critique.accepted || approveCritiqueOverride
                  ? 'border-success/30 bg-success/10 text-success'
                  : 'border-destructive/30 bg-destructive/10 text-red-300',
              )}
            >
              {approveCritiqueOverride
                ? 'Critic Overridden (Approved)'
                : critique.accepted
                  ? 'Approved by Critic'
                  : `Revision Requested (${critique.issues?.length ?? 0})`}
            </Badge>
          ) : (
            <span className="text-[11px] text-muted-foreground">No report yet</span>
          )}
        </div>

        {critique && (
          <div className="rounded-md border border-border/80 bg-secondary/30 p-3 text-xs">
            <p className="leading-relaxed text-zinc-300">
              {critique.summary || 'Critic inspection completed without summary comments.'}
            </p>
            {isEditable && !critique.accepted && (
              <div className="mt-2.5 flex flex-wrap items-center gap-2 border-t border-border/60 pt-2.5">
                <span className="text-[11px] text-muted-foreground">Report decision:</span>
                <Button
                  type="button"
                  size="xs"
                  variant={!approveCritiqueOverride ? 'default' : 'outline'}
                  onClick={() => onToggleApproveCritique(false)}
                >
                  <Check className="size-3" />
                  Accept Critique
                </Button>
                <Button
                  type="button"
                  size="xs"
                  variant={approveCritiqueOverride ? 'default' : 'outline'}
                  onClick={() => onToggleApproveCritique(true)}
                  className={cn(
                    approveCritiqueOverride && 'bg-warning text-warning-foreground hover:bg-warning/90',
                  )}
                >
                  <SlidersHorizontal className="size-3" />
                  Override Critic Decision
                </Button>
              </div>
            )}
          </div>
        )}

        {critique && (critique.issues?.length ?? 0) > 0 ? (
          <div className="space-y-2.5">
            {critique.issues.map((issue, idx) => (
              <CriticIssueCard
                key={`${issue.category}-${issue.line ?? 'none'}-${idx}`}
                issue={issue}
                index={idx}
                decision={issueDecisions[idx] ?? 'pending'}
                isEditable={isEditable}
                onDecision={(decision) => onIssueDecision(idx, decision)}
                onJumpToLine={onJumpToLine}
              />
            ))}
          </div>
        ) : (
          <p className="rounded-md border border-dashed border-border/70 px-3 py-4 text-center text-xs text-muted-foreground">
            No Critic annotations flagged for this draft.
          </p>
        )}
      </section>

      {/* Low-Confidence DTC Flags */}
      <section aria-labelledby="dtc-flags-heading" className="space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <AlertTriangle className="size-4 text-warning" />
            <h3 id="dtc-flags-heading" className="text-xs font-semibold uppercase tracking-wide text-zinc-200">
              Low-Confidence DTC Flags
            </h3>
          </div>
          <span className="text-[11px] text-muted-foreground">
            {ambiguousSections.length} block{ambiguousSections.length === 1 ? '' : 's'}
          </span>
        </div>

        {ambiguousSections.length > 0 ? (
          <div className="space-y-2.5">
            {ambiguousSections.map((section) => (
              <AmbiguousDtcFlagCard
                key={section.block_index}
                section={section}
                decision={blockDecisions[section.block_index] ?? 'pending'}
                stagedOverride={blockOverrides[section.block_index]}
                isEditable={isEditable}
                onAccept={() => onAcceptBlock(section)}
                onSaveOverride={onSaveBlockOverride}
                onClear={() => onClearBlockAction(section.block_index)}
                onApplySnippetToLatex={onApplySnippetToLatex}
              />
            ))}
          </div>
        ) : (
          <p className="rounded-md border border-dashed border-border/70 px-3 py-4 text-center text-xs text-muted-foreground">
            All DTC blocks meet the confidence threshold.
          </p>
        )}
      </section>

      {/* Compiler Diagnostics */}
      {compilerErrors.length > 0 && (
        <section aria-labelledby="compiler-errors-heading" className="space-y-2">
          <div className="flex items-center gap-2">
            <CircleAlert className="size-4 text-destructive" />
            <h3 id="compiler-errors-heading" className="text-xs font-semibold uppercase tracking-wide text-zinc-200">
              LaTeX Compiler Diagnostics
            </h3>
          </div>
          <div className="space-y-2">
            {compilerErrors.map((err, idx) => (
              <div
                key={`${err.kind}-${err.line ?? idx}-${idx}`}
                className="rounded-md border border-destructive/30 bg-destructive/5 p-2.5 text-xs"
              >
                <div className="flex items-center gap-2">
                  <Badge variant="destructive" className="text-[10px] font-mono">
                    {err.kind}
                  </Badge>
                  {err.line !== null && (
                    <button
                      type="button"
                      onClick={() => onJumpToLine(err.line!)}
                      className="font-mono text-[11px] text-primary hover:underline"
                    >
                      Line {err.line}
                    </button>
                  )}
                </div>
                <p className="mt-1 text-red-200">{err.message}</p>
                {err.context && (
                  <pre className="mt-1 overflow-x-auto font-mono text-[10px] text-zinc-400">
                    {err.context}
                  </pre>
                )}
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Override Audit Trail */}
      {humanOverrides.length > 0 && (
        <section aria-labelledby="override-history-heading" className="space-y-2">
          <div className="flex items-center gap-2">
            <FileWarning className="size-4 text-muted-foreground" />
            <h3 id="override-history-heading" className="text-xs font-semibold uppercase tracking-wide text-zinc-200">
              HITL Override History
            </h3>
          </div>
          <ul className="space-y-1.5">
            {humanOverrides.map((record, idx) => (
              <li
                key={`${record.timestamp}-${idx}`}
                className="rounded border border-border/70 bg-secondary/25 px-3 py-2 text-[11px] text-zinc-300"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-medium text-zinc-100">
                    {record.approved ? 'Approved' : 'Rejected'}
                    {record.edited_tex_applied ? ' · LaTeX edited' : ''}
                    {record.critique_overridden ? ' · Critique overridden' : ''}
                  </span>
                  <span className="font-mono text-[10px] text-muted-foreground">
                    {new Date(record.timestamp).toLocaleString()}
                  </span>
                </div>
                {(record.block_indices_overridden?.length ?? 0) > 0 && (
                  <p className="mt-0.5 text-zinc-400">
                    Blocks modified: {record.block_indices_overridden.map((i) => `#${i}`).join(', ')}
                  </p>
                )}
                {record.comment && <p className="mt-0.5 text-zinc-300">{record.comment}</p>}
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  )
}

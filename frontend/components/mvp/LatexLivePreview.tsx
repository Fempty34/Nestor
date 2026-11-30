'use client'

import { Fragment, useMemo } from 'react'
import katex from 'katex'
import { parseLatexDocument, type BlockNode, type InlineNode } from '@/lib/latex-preview'
import { cn } from '@/lib/utils'

function renderKatexHtml(tex: string, displayMode: boolean): string {
  return katex.renderToString(tex, {
    displayMode,
    throwOnError: false,
    strict: false,
    trust: false,
    errorColor: '#ef4444',
  })
}

export function MathSnippet({
  tex,
  displayMode = false,
  className,
}: {
  tex: string
  displayMode?: boolean
  className?: string
}) {
  const html = useMemo(() => renderKatexHtml(tex, displayMode), [tex, displayMode])
  return (
    <span
      className={cn(displayMode ? 'block overflow-x-auto py-1 text-center' : 'inline-block align-baseline', className)}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  )
}

function renderInlineNodes(nodes: InlineNode[], keyPrefix: string) {
  return nodes.map((node, index) => {
    const key = `${keyPrefix}-${index}`
    switch (node.type) {
      case 'text':
        return <Fragment key={key}>{node.text}</Fragment>
      case 'bold':
        return (
          <strong key={key} className="font-semibold text-zinc-100">
            {renderInlineNodes(node.children, key)}
          </strong>
        )
      case 'italic':
        return (
          <em key={key} className="italic text-zinc-200">
            {renderInlineNodes(node.children, key)}
          </em>
        )
      case 'code':
        return (
          <code
            key={key}
            className="rounded border border-border bg-secondary/80 px-1 py-0.5 font-mono text-[12px] text-zinc-200"
          >
            {node.text}
          </code>
        )
      case 'math':
        return <MathSnippet key={key} tex={node.tex} displayMode={false} className="mx-0.5 text-zinc-100" />
      case 'linebreak':
        return <br key={key} />
    }
  })
}

const CALLOUT_LABELS: Record<string, string> = {
  theorem: 'Theorem',
  lemma: 'Lemma',
  proposition: 'Proposition',
  corollary: 'Corollary',
  definition: 'Definition',
  remark: 'Remark',
  example: 'Example',
  proof: 'Proof',
  note: 'Note',
  claim: 'Claim',
  axiom: 'Axiom',
  exercise: 'Exercise',
  problem: 'Problem',
  solution: 'Solution',
  conjecture: 'Conjecture',
  fact: 'Fact',
  observation: 'Observation',
  notation: 'Notation',
  assumption: 'Assumption',
  summary: 'Summary',
  warning: 'Warning',
  abstract: 'Abstract',
}

function calloutAccentClass(kind: string): string {
  switch (kind) {
    case 'theorem':
    case 'lemma':
    case 'proposition':
    case 'corollary':
    case 'conjecture':
    case 'fact':
      return 'border-l-primary bg-primary/5'
    case 'definition':
    case 'axiom':
    case 'notation':
    case 'assumption':
      return 'border-l-emerald-500 bg-emerald-500/5'
    case 'proof':
    case 'solution':
      return 'border-l-zinc-500 bg-white/[0.02]'
    case 'remark':
    case 'note':
    case 'example':
    case 'exercise':
    case 'problem':
    case 'observation':
    case 'summary':
    case 'warning':
    case 'abstract':
      return 'border-l-amber-400 bg-amber-400/5'
    default:
      return 'border-l-border bg-secondary/30'
  }
}

function renderBlockNodes(blocks: BlockNode[], keyPrefix: string) {
  return blocks.map((block, index) => {
    const key = `${keyPrefix}-b-${index}`
    switch (block.type) {
      case 'heading': {
        const headingClass =
          block.level === 1
            ? 'mt-5 mb-2 border-b border-border/70 pb-1.5 text-lg font-semibold tracking-tight text-zinc-50 first:mt-0'
            : block.level === 2
              ? 'mt-4 mb-1.5 text-base font-semibold text-zinc-100 first:mt-0'
              : 'mt-3 mb-1 text-sm font-semibold text-zinc-200 first:mt-0'
        const Tag = block.level === 1 ? 'h2' : block.level === 2 ? 'h3' : 'h4'
        return (
          <Tag key={key} className={headingClass}>
            {renderInlineNodes(block.children, key)}
          </Tag>
        )
      }
      case 'paragraph':
        return (
          <p key={key} className="my-2.5 text-[14px] leading-relaxed text-zinc-300 first:mt-0">
            {renderInlineNodes(block.children, key)}
          </p>
        )
      case 'displayMath':
        return (
          <div
            key={key}
            className="my-3 overflow-x-auto rounded-md border border-border/60 bg-zinc-950/60 px-4 py-3 text-zinc-100"
          >
            <MathSnippet tex={block.tex} displayMode />
          </div>
        )
      case 'list': {
        const ListTag = block.ordered ? 'ol' : 'ul'
        return (
          <ListTag
            key={key}
            className={cn(
              'my-2.5 space-y-1.5 pl-6 text-[14px] text-zinc-300',
              block.ordered ? 'list-decimal' : 'list-disc',
            )}
          >
            {block.items.map((item, itemIdx) => (
              <li key={`${key}-li-${itemIdx}`} className="leading-relaxed">
                {renderInlineNodes(item, `${key}-li-${itemIdx}`)}
              </li>
            ))}
          </ListTag>
        )
      }
      case 'callout': {
        const label = block.kindLabel ?? CALLOUT_LABELS[block.kind] ?? block.kind
        return (
          <div
            key={key}
            className={cn(
              'my-3.5 rounded-r-md border border-border/60 border-l-2 px-4 py-3',
              calloutAccentClass(block.kind),
            )}
          >
            <div className="mb-1.5 flex items-baseline gap-1.5 text-[13px] font-semibold text-zinc-100">
              <span>{label}</span>
              {(block.titleNodes || block.title) && (
                <span className="font-normal text-zinc-400">
                  ({block.titleNodes ? renderInlineNodes(block.titleNodes, `${key}-title`) : block.title})
                </span>
              )}
            </div>
            <div className="space-y-2">{renderBlockNodes(block.children, key)}</div>
          </div>
        )
      }
    }
  })
}

export function LatexLivePreview({
  source,
  className,
}: {
  source: string
  className?: string
}) {
  const parsed = useMemo(() => parseLatexDocument(source), [source])

  if (!source.trim()) {
    return (
      <div className={cn('flex h-full items-center justify-center p-8 text-center', className)}>
        <p className="text-xs text-muted-foreground">
          No LaTeX source available yet. Type or paste LaTeX in the left editor to preview rendered math.
        </p>
      </div>
    )
  }

  return (
    <div className={cn('px-6 py-5 font-[var(--font-tex)]', className)}>
      {(parsed.titleNodes || parsed.title) && (
        <h1 className="mb-4 text-xl font-semibold tracking-tight text-zinc-50">
          {parsed.titleNodes ? renderInlineNodes(parsed.titleNodes, 'doc-title') : parsed.title}
        </h1>
      )}
      {parsed.blocks.length > 0 ? (
        <div>{renderBlockNodes(parsed.blocks, 'doc')}</div>
      ) : (
        <p className="text-xs text-muted-foreground">
          Preamble only — add content inside <code className="font-mono">\begin&#123;document&#125;</code> to preview.
        </p>
      )}
    </div>
  )
}

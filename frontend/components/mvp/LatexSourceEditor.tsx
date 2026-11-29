'use client'

import { useEffect, useMemo, useRef, type KeyboardEvent } from 'react'
import { cn } from '@/lib/utils'

export interface HighlightedLine {
  line: number
  severity: 'error' | 'warning'
  label: string
}

type Props = {
  value: string
  onChange: (nextValue: string) => void
  readOnly?: boolean
  highlightedLines?: HighlightedLine[]
  focusLine?: { line: number; seq: number } | null
  className?: string
}

export function LatexSourceEditor({
  value,
  onChange,
  readOnly = false,
  highlightedLines = [],
  focusLine = null,
  className,
}: Props) {
  const textareaRef = useRef<HTMLTextAreaElement>(null)
  const gutterRef = useRef<HTMLDivElement>(null)

  const lines = useMemo(() => value.split('\n'), [value])

  const lineSeverityMap = useMemo(() => {
    const map = new Map<number, HighlightedLine>()
    for (const item of highlightedLines) {
      const existing = map.get(item.line)
      if (!existing || item.severity === 'error') {
        map.set(item.line, item)
      }
    }
    return map
  }, [highlightedLines])

  useEffect(() => {
    if (!focusLine || !textareaRef.current) return
    const targetLine = Math.max(1, Math.min(focusLine.line, lines.length))
    const charOffset = lines
      .slice(0, targetLine - 1)
      .reduce((sum, current) => sum + current.length + 1, 0)
    const lineLength = lines[targetLine - 1]?.length ?? 0

    const el = textareaRef.current
    el.focus()
    el.setSelectionRange(charOffset, charOffset + lineLength)

    const lineHeightPx = 21
    const targetScrollTop = Math.max(0, (targetLine - 4) * lineHeightPx)
    el.scrollTop = targetScrollTop
    if (gutterRef.current) {
      gutterRef.current.scrollTop = targetScrollTop
    }
  }, [focusLine, lines])

  const handleScroll = () => {
    if (textareaRef.current && gutterRef.current) {
      gutterRef.current.scrollTop = textareaRef.current.scrollTop
    }
  }

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (readOnly || event.key !== 'Tab') return
    event.preventDefault()
    const el = event.currentTarget
    const start = el.selectionStart
    const end = el.selectionEnd
    const nextValue = `${value.slice(0, start)}  ${value.slice(end)}`
    onChange(nextValue)
    window.requestAnimationFrame(() => {
      el.selectionStart = start + 2
      el.selectionEnd = start + 2
    })
  }

  return (
    <div
      className={cn(
        'relative flex min-h-0 flex-1 overflow-hidden bg-zinc-950/90 font-mono text-[12.5px] leading-[21px]',
        className,
      )}
    >
      <div
        ref={gutterRef}
        aria-hidden="true"
        className="w-12 shrink-0 select-none overflow-hidden border-r border-border/70 bg-zinc-950 py-3 text-right text-zinc-600"
      >
        {lines.map((_, idx) => {
          const lineNum = idx + 1
          const flag = lineSeverityMap.get(lineNum)
          return (
            <div
              key={lineNum}
              title={flag?.label}
              className={cn(
                'flex items-center justify-end gap-1 px-2',
                flag?.severity === 'error' && 'bg-destructive/15 font-semibold text-red-400',
                flag?.severity === 'warning' && 'bg-warning/15 font-semibold text-amber-300',
                focusLine?.line === lineNum && 'ring-1 ring-inset ring-primary/60',
              )}
            >
              {flag && (
                <span
                  className={cn(
                    'size-1.5 rounded-full',
                    flag.severity === 'error' ? 'bg-destructive' : 'bg-warning',
                  )}
                />
              )}
              <span>{lineNum}</span>
            </div>
          )
        })}
      </div>

      <textarea
        ref={textareaRef}
        value={value}
        readOnly={readOnly}
        spellCheck={false}
        aria-label="LaTeX source editor"
        onScroll={handleScroll}
        onKeyDown={handleKeyDown}
        onChange={(event) => onChange(event.target.value)}
        className={cn(
          'min-h-0 flex-1 resize-none bg-transparent px-4 py-3 font-mono text-[12.5px] leading-[21px] text-zinc-100 outline-none selection:bg-primary/30',
          readOnly && 'cursor-default text-zinc-300',
        )}
      />
    </div>
  )
}

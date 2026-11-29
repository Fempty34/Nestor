'use client'

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  ArrowDownToLine,
  Pause,
  Play,
  RefreshCw,
  Search,
  Trash2,
  X,
} from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { getAdminLogs, subscribeToAdminLogs } from '@/lib/api-client'
import { cn } from '@/lib/utils'
import type { AdminLogEntry } from '@/types/admin'

const LOG_LEVELS = ['ALL', 'DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'] as const

const LEVEL_BADGE_STYLES: Record<string, string> = {
  DEBUG: 'border-zinc-500/30 bg-zinc-500/10 text-zinc-300',
  INFO: 'border-sky-500/30 bg-sky-500/10 text-sky-300',
  WARNING: 'border-amber-500/30 bg-amber-500/10 text-amber-200',
  ERROR: 'border-red-500/30 bg-red-500/10 text-red-200',
  CRITICAL: 'border-rose-500/50 bg-rose-500/20 text-rose-100 font-semibold',
}

function formatLogTimestamp(iso: string): string {
  const parsed = new Date(iso)
  if (Number.isNaN(parsed.getTime())) return iso
  return parsed.toLocaleTimeString([], {
    hour12: false,
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  })
}

interface AdminLogsViewProps {
  adminToken?: string
  onAuthError?: (message: string) => void
}

export function AdminLogsView({ adminToken, onAuthError }: AdminLogsViewProps) {
  const [logs, setLogs] = useState<AdminLogEntry[]>([])
  const [totalCount, setTotalCount] = useState<number>(0)
  const [bufferCapacity, setBufferCapacity] = useState<number>(1000)
  const [levelFilter, setLevelFilter] = useState<string>('ALL')
  const [requestIdFilter, setRequestIdFilter] = useState<string>('')
  const [searchQuery, setSearchQuery] = useState<string>('')
  const [autoScroll, setAutoScroll] = useState<boolean>(true)
  const [liveEnabled, setLiveEnabled] = useState<boolean>(true)
  const [streamConnected, setStreamConnected] = useState<boolean>(false)
  const [loading, setLoading] = useState<boolean>(false)
  const [error, setError] = useState<string | null>(null)

  const scrollContainerRef = useRef<HTMLDivElement | null>(null)

  const effectiveLevel = levelFilter === 'ALL' ? undefined : levelFilter
  const effectiveRequestId = requestIdFilter.trim() || undefined
  const effectiveSearch = searchQuery.trim() || undefined

  const fetchLogs = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const response = await getAdminLogs(
        {
          level: effectiveLevel,
          request_id: effectiveRequestId,
          search: effectiveSearch,
          limit: 200,
          order: 'asc',
        },
        adminToken,
      )
      setLogs(response.items)
      setTotalCount(response.total)
      setBufferCapacity(response.buffer_capacity)
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Unable to load admin logs'
      setError(message)
      if (
        err instanceof Error &&
        'status' in err &&
        (err.status === 401 || err.status === 403)
      ) {
        onAuthError?.(message)
      }
    } finally {
      setLoading(false)
    }
  }, [adminToken, effectiveLevel, effectiveRequestId, effectiveSearch, onAuthError])

  useEffect(() => {
    void fetchLogs()
  }, [fetchLogs])

  useEffect(() => {
    if (!liveEnabled) {
      setStreamConnected(false)
      return
    }

    const unsubscribe = subscribeToAdminLogs(
      {
        level: effectiveLevel,
        request_id: effectiveRequestId,
        search: effectiveSearch,
        tail: 0,
      },
      {
        onOpen: () => setStreamConnected(true),
        onLog: (entry) => {
          setLogs((prev) => [...prev.slice(-499), entry])
          setTotalCount((prev) => prev + 1)
        },
        onError: (msg) => {
          setStreamConnected(false)
          setError(msg)
        },
        onClose: () => setStreamConnected(false),
      },
    )

    return () => {
      unsubscribe()
    }
  }, [effectiveLevel, effectiveRequestId, effectiveSearch, liveEnabled])

  useEffect(() => {
    if (!autoScroll) return
    const el = scrollContainerRef.current
    if (!el) return
    el.scrollTop = el.scrollHeight
  }, [logs, autoScroll])

  const filteredLogs = useMemo(() => {
    return logs.filter((entry) => {
      if (effectiveLevel && entry.level.toUpperCase() !== effectiveLevel) return false
      if (effectiveRequestId && entry.request_id !== effectiveRequestId) return false
      if (effectiveSearch) {
        const needle = effectiveSearch.toLowerCase()
        const inMessage = entry.message.toLowerCase().includes(needle)
        const inException = entry.exception?.toLowerCase().includes(needle) ?? false
        const inLogger = entry.logger.toLowerCase().includes(needle)
        if (!inMessage && !inException && !inLogger) return false
      }
      return true
    })
  }, [logs, effectiveLevel, effectiveRequestId, effectiveSearch])

  return (
    <div className="flex flex-col gap-4">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <h2 className="text-sm font-medium">Live Application &amp; Pipeline Logs</h2>
          <span
            className={cn(
              'inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-[11px]',
              liveEnabled && streamConnected
                ? 'border-success/30 bg-success/10 text-success'
                : 'border-white/10 bg-white/[0.03] text-muted-foreground',
            )}
          >
            <span
              className={cn(
                'size-1.5 rounded-full',
                liveEnabled && streamConnected ? 'bg-success animate-pulse' : 'bg-zinc-500',
              )}
            />
            {liveEnabled ? (streamConnected ? 'Live Stream' : 'Connecting…') : 'Stream Paused'}
          </span>
          <span className="text-[11px] text-muted-foreground tabular-nums">
            {filteredLogs.length} shown ({totalCount} / {bufferCapacity} buffered)
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Button
            type="button"
            variant="outline"
            size="xs"
            onClick={() => setAutoScroll((prev) => !prev)}
            className={cn(
              'gap-1.5 text-xs',
              autoScroll && 'border-primary/50 bg-primary/15 text-primary',
            )}
          >
            <ArrowDownToLine className="size-3.5" />
            Auto-scroll: {autoScroll ? 'On' : 'Off'}
          </Button>
          <Button
            type="button"
            variant="outline"
            size="xs"
            onClick={() => setLiveEnabled((prev) => !prev)}
            className="gap-1.5 text-xs"
          >
            {liveEnabled ? <Pause className="size-3.5" /> : <Play className="size-3.5" />}
            {liveEnabled ? 'Pause' : 'Resume'}
          </Button>
          <Button
            type="button"
            variant="ghost"
            size="xs"
            onClick={() => setLogs([])}
            className="gap-1.5 text-xs text-muted-foreground"
          >
            <Trash2 className="size-3.5" />
            Clear
          </Button>
          <Button
            type="button"
            variant="ghost"
            size="xs"
            disabled={loading}
            onClick={() => void fetchLogs()}
            className="gap-1.5 text-xs text-muted-foreground"
          >
            <RefreshCw className={cn('size-3.5', loading && 'animate-spin')} />
            Refresh
          </Button>
        </div>
      </div>

      {/* Filters */}
      <div className="flex flex-col gap-3 rounded-xl border border-white/10 bg-[#111113] p-3 sm:flex-row sm:items-center">
        <div className="flex flex-wrap gap-1.5">
          {LOG_LEVELS.map((level) => {
            const active = levelFilter === level
            return (
              <button
                key={level}
                type="button"
                aria-pressed={active}
                onClick={() => setLevelFilter(level)}
                className={cn(
                  'rounded-md border px-2.5 py-1 text-[11px] font-medium transition-colors',
                  active
                    ? 'border-primary bg-primary text-primary-foreground'
                    : 'border-white/10 bg-white/[0.03] text-zinc-400 hover:bg-white/[0.07] hover:text-zinc-100',
                )}
              >
                {level}
              </button>
            )
          })}
        </div>

        <div className="flex flex-1 flex-col gap-2 sm:flex-row">
          <div className="relative flex-1">
            <Search className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-muted-foreground" />
            <Input
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search message, logger, or exception…"
              aria-label="Search logs"
              className="h-8 pl-8 text-xs"
            />
          </div>
          <div className="relative sm:w-44">
            <Input
              value={requestIdFilter}
              onChange={(e) => setRequestIdFilter(e.target.value)}
              placeholder="Request ID…"
              aria-label="Filter by request ID"
              className="h-8 pr-7 font-mono text-xs"
            />
            {requestIdFilter && (
              <button
                type="button"
                aria-label="Clear request ID filter"
                onClick={() => setRequestIdFilter('')}
                className="absolute top-1/2 right-2 -translate-y-1/2 text-muted-foreground hover:text-foreground"
              >
                <X className="size-3.5" />
              </button>
            )}
          </div>
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="rounded-lg border border-destructive/30 bg-destructive/10 px-3 py-2 text-xs text-red-200"
        >
          {error}
        </div>
      )}

      {/* Log Table */}
      <div
        ref={scrollContainerRef}
        className="max-h-[540px] overflow-auto rounded-xl border border-white/10 bg-[#0b0b0d]"
      >
        {filteredLogs.length === 0 ? (
          <div className="py-12 text-center text-xs text-muted-foreground">
            {loading ? 'Loading logs…' : 'No log entries match the current filters.'}
          </div>
        ) : (
          <table className="w-full border-collapse text-left font-mono text-xs">
            <thead className="sticky top-0 z-10 border-b border-white/10 bg-[#111113] text-[11px] uppercase tracking-wider text-muted-foreground">
              <tr>
                <th className="w-24 px-3 py-2 font-medium">Time</th>
                <th className="w-24 px-3 py-2 font-medium">Level</th>
                <th className="w-28 px-3 py-2 font-medium">Request ID</th>
                <th className="w-44 px-3 py-2 font-medium">Logger</th>
                <th className="px-3 py-2 font-medium">Message</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.05]">
              {filteredLogs.map((entry, idx) => {
                const levelUpper = entry.level.toUpperCase()
                const badgeClass =
                  LEVEL_BADGE_STYLES[levelUpper] ?? 'border-white/15 bg-white/5 text-zinc-200'
                return (
                  <tr
                    key={`${entry.timestamp}-${entry.request_id}-${idx}`}
                    className="align-top hover:bg-white/[0.03]"
                  >
                    <td className="px-3 py-2 whitespace-nowrap text-zinc-400 tabular-nums">
                      {formatLogTimestamp(entry.timestamp)}
                    </td>
                    <td className="px-3 py-2 whitespace-nowrap">
                      <Badge variant="outline" className={cn('text-[10px]', badgeClass)}>
                        {levelUpper}
                      </Badge>
                    </td>
                    <td className="px-3 py-2 whitespace-nowrap">
                      {entry.request_id && entry.request_id !== '-' ? (
                        <button
                          type="button"
                          onClick={() => setRequestIdFilter(entry.request_id)}
                          title="Filter by this request ID"
                          className="rounded bg-white/[0.05] px-1.5 py-0.5 text-[11px] text-sky-300 hover:bg-white/10"
                        >
                          {entry.request_id}
                        </button>
                      ) : (
                        <span className="text-zinc-500">-</span>
                      )}
                    </td>
                    <td className="px-3 py-2 text-[11px] text-zinc-400 break-all">
                      {entry.logger}
                    </td>
                    <td className="px-3 py-2 text-zinc-100 break-words">
                      <div>{entry.message}</div>
                      {entry.exception && (
                        <pre className="mt-1.5 overflow-x-auto rounded border border-destructive/30 bg-destructive/10 p-2 text-[11px] text-red-200 whitespace-pre-wrap">
                          {entry.exception}
                        </pre>
                      )}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        )}
      </div>
    </div>
  )
}

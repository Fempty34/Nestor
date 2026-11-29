'use client'

import { useMemo } from 'react'
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Clock,
  Layers,
  RefreshCw,
} from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import type { AdminStatsResponse } from '@/types/admin'

interface AdminStatsViewProps {
  stats: AdminStatsResponse | null
  loading: boolean
  error: string | null
  onRefresh: () => void
}

function formatDuration(seconds: number | null): string {
  if (seconds === null || Number.isNaN(seconds)) return '—'
  if (seconds < 60) return `${seconds.toFixed(1)}s`
  const mins = Math.floor(seconds / 60)
  const rem = seconds % 60
  return `${mins}m ${rem.toFixed(0)}s`
}

export function AdminStatsView({ stats, loading, error, onRefresh }: AdminStatsViewProps) {
  const avgTotalSeconds = useMemo(() => {
    if (!stats) return null
    const values = [
      stats.stage_durations.preprocessing_seconds,
      stats.stage_durations.conspect_seconds,
      stats.stage_durations.compile_seconds,
    ].filter((v): v is number => v !== null && !Number.isNaN(v))
    if (values.length === 0) return null
    return values.reduce((acc, v) => acc + v, 0)
  }, [stats])

  const stageRows = useMemo(() => {
    if (!stats) return []
    const items = [
      {
        id: 'preprocessing',
        label: 'Preprocessing (FFmpeg & Multimodal)',
        seconds: stats.stage_durations.preprocessing_seconds,
        barClass: 'bg-sky-500',
      },
      {
        id: 'conspect',
        label: 'Conspect Loop (Drafting & Critic)',
        seconds: stats.stage_durations.conspect_seconds,
        barClass: 'bg-violet-500',
      },
      {
        id: 'compile',
        label: 'LaTeX Compile & Patching',
        seconds: stats.stage_durations.compile_seconds,
        barClass: 'bg-emerald-500',
      },
    ]
    const maxSec = Math.max(
      1,
      ...items.map((item) => (item.seconds !== null ? item.seconds : 0)),
    )
    return items.map((item) => ({
      ...item,
      pct: item.seconds !== null ? Math.round((item.seconds / maxSec) * 100) : 0,
    }))
  }, [stats])

  if (error) {
    return (
      <div
        role="alert"
        className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-destructive/30 bg-destructive/10 px-4 py-3 text-xs text-red-200"
      >
        <span>{error}</span>
        <Button type="button" size="xs" variant="outline" onClick={onRefresh}>
          Retry
        </Button>
      </div>
    )
  }

  if (loading && !stats) {
    return (
      <div className="grid gap-4 sm:grid-cols-3">
        {[1, 2, 3].map((idx) => (
          <div
            key={idx}
            className="h-28 animate-pulse rounded-xl border border-white/10 bg-white/[0.02]"
          />
        ))}
      </div>
    )
  }

  if (!stats) return null

  const successPct = `${(stats.success_rate * 100).toFixed(1)}%`

  return (
    <div className="flex flex-col gap-6">
      <div className="flex items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-medium">Pipeline Telemetry &amp; Outcomes</h2>
          <p className="mt-0.5 text-xs text-muted-foreground">
            Aggregated job counts, success rate, stage latencies, and per-course distribution.
          </p>
        </div>
        <Button
          type="button"
          variant="ghost"
          size="sm"
          disabled={loading}
          onClick={onRefresh}
          className="h-7 gap-1.5 text-xs text-muted-foreground"
        >
          <RefreshCw className={`size-3.5 ${loading ? 'animate-spin' : ''}`} />
          Refresh
        </Button>
      </div>

      {/* KPI Cards */}
      <div className="grid gap-4 sm:grid-cols-3">
        <div className="rounded-xl border border-white/10 bg-[#111113] p-4">
          <div className="flex items-center justify-between text-xs text-muted-foreground">
            <span>Total Jobs</span>
            <Layers className="size-4 text-sky-400" />
          </div>
          <div className="mt-2 text-2xl font-semibold tracking-tight tabular-nums">
            {stats.total_sessions}
          </div>
          <div className="mt-2 flex flex-wrap gap-1.5 text-[11px] text-muted-foreground">
            <span>{stats.active_sessions} active</span>
            <span>·</span>
            <span>{stats.pending_sessions} pending</span>
            <span>·</span>
            <span>{stats.paused_sessions} paused</span>
          </div>
        </div>

        <div className="rounded-xl border border-white/10 bg-[#111113] p-4">
          <div className="flex items-center justify-between text-xs text-muted-foreground">
            <span>Success Rate</span>
            <CheckCircle2 className="size-4 text-emerald-400" />
          </div>
          <div className="mt-2 text-2xl font-semibold tracking-tight tabular-nums">
            {successPct}
          </div>
          <div className="mt-2 flex flex-wrap gap-1.5 text-[11px] text-muted-foreground">
            <span className="text-emerald-400">{stats.completed_sessions} completed</span>
            <span>·</span>
            <span className="text-red-400">{stats.failed_sessions} failed</span>
          </div>
        </div>

        <div className="rounded-xl border border-white/10 bg-[#111113] p-4">
          <div className="flex items-center justify-between text-xs text-muted-foreground">
            <span>Avg Processing Time</span>
            <Clock className="size-4 text-violet-400" />
          </div>
          <div className="mt-2 text-2xl font-semibold tracking-tight tabular-nums">
            {formatDuration(avgTotalSeconds)}
          </div>
          <div className="mt-2 text-[11px] text-muted-foreground">
            Sum of average stage durations
          </div>
        </div>
      </div>

      {/* Per-Stage Breakdown & Error Breakdown */}
      <div className="grid gap-4 lg:grid-cols-2">
        <section className="rounded-xl border border-white/10 bg-[#111113] p-4">
          <div className="mb-4 flex items-center justify-between">
            <h3 className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-muted-foreground">
              <Activity className="size-3.5 text-primary" />
              Per-Stage Average Duration
            </h3>
          </div>
          <div className="flex flex-col gap-3.5">
            {stageRows.map((stage) => (
              <div key={stage.id} className="flex flex-col gap-1.5">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-zinc-200">{stage.label}</span>
                  <span className="font-mono text-zinc-400 tabular-nums">
                    {formatDuration(stage.seconds)}
                  </span>
                </div>
                <div className="h-2 w-full overflow-hidden rounded-full bg-white/[0.06]">
                  <div
                    className={`h-full rounded-full transition-all ${stage.barClass}`}
                    style={{ width: `${stage.pct}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </section>

        <section className="rounded-xl border border-white/10 bg-[#111113] p-4">
          <div className="mb-4 flex items-center justify-between">
            <h3 className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-muted-foreground">
              <AlertTriangle className="size-3.5 text-warning" />
              Error &amp; Diagnostic Breakdown
            </h3>
          </div>
          {stats.error_breakdown.length === 0 ? (
            <p className="py-6 text-center text-xs text-muted-foreground">
              No diagnostic errors recorded.
            </p>
          ) : (
            <div className="flex flex-col gap-2">
              {stats.error_breakdown.map((item) => (
                <div
                  key={item.category}
                  className="flex items-center justify-between rounded-lg border border-white/[0.06] bg-white/[0.02] px-3 py-2 text-xs"
                >
                  <span className="font-mono text-zinc-200">{item.category}</span>
                  <Badge variant="outline" className="border-destructive/30 bg-destructive/10 text-red-200 tabular-nums">
                    {item.count}
                  </Badge>
                </div>
              ))}
            </div>
          )}
        </section>
      </div>

      {/* Per-Course Breakdown */}
      <section className="rounded-xl border border-white/10 bg-[#111113] p-4">
        <h3 className="mb-3 text-xs font-medium uppercase tracking-wider text-muted-foreground">
          Per-Course Breakdown
        </h3>
        {stats.course_distribution.length === 0 ? (
          <p className="py-6 text-center text-xs text-muted-foreground">
            No course sessions recorded yet.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-white/10 text-[11px] uppercase tracking-wider text-muted-foreground">
                  <th className="py-2 pr-4 font-medium">Course</th>
                  <th className="px-3 py-2 font-medium text-right">Total</th>
                  <th className="px-3 py-2 font-medium text-right">Completed</th>
                  <th className="px-3 py-2 font-medium text-right">Paused</th>
                  <th className="px-3 py-2 font-medium text-right">Failed</th>
                  <th className="pl-3 py-2 font-medium text-right">Completion</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/[0.06]">
                {stats.course_distribution.map((course) => {
                  const rate =
                    course.total_sessions > 0
                      ? Math.round((course.completed_sessions / course.total_sessions) * 100)
                      : 0
                  return (
                    <tr key={course.course_id ?? course.course_name} className="hover:bg-white/[0.02]">
                      <td className="py-2.5 pr-4 font-medium text-zinc-100">
                        {course.course_name}
                        {course.course_id && (
                          <span className="ml-2 font-mono text-[11px] text-muted-foreground">
                            {course.course_id}
                          </span>
                        )}
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono tabular-nums">
                        {course.total_sessions}
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono text-emerald-400 tabular-nums">
                        {course.completed_sessions}
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono text-amber-300 tabular-nums">
                        {course.paused_sessions}
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono text-red-400 tabular-nums">
                        {course.failed_sessions}
                      </td>
                      <td className="pl-3 py-2.5 text-right font-mono text-zinc-300 tabular-nums">
                        {rate}%
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  )
}

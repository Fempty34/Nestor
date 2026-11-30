'use client'

import { useCallback, useEffect, useMemo, useState } from 'react'
import Link from 'next/link'
import {
  Activity,
  ArrowUpRight,
  Bird,
  CircleAlert,
  LoaderCircle,
  RefreshCw,
  ShieldCheck,
  Wifi,
  WifiOff,
  X,
} from 'lucide-react'
import { Button, buttonVariants } from '@/components/ui/button'
import { PipelineCard } from '@/components/mvp/PipelineCard'
import { UploadZone } from '@/components/mvp/UploadZone'
import { useLectures } from '@/components/mvp/use-lectures'
import { downloadLecturePdf, getCourses } from '@/lib/api-client'
import { cn } from '@/lib/utils'
import type { Course } from '@/types/lecture'

const DEFAULT_COURSES: Course[] = [
  { id: 'math-analysis', name: 'Mathematical Analysis' },
  { id: 'linear-algebra', name: 'Linear Algebra' },
  { id: 'discrete-math', name: 'Discrete Math' },
]

export function LectureDashboard() {
  const {
    lectures,
    loading,
    error,
    wsError,
    wsStatus,
    wsReconnectAttempt,
    wsMaxReconnectAttempts,
    isOnline,
    refresh,
    reconnectStreams,
    upload,
    retry,
    replace,
    cancel,
    remove,
  } = useLectures()
  const [courses, setCourses] = useState<Course[]>(DEFAULT_COURSES)
  const [activeCourse, setActiveCourse] = useState<string | null>(null)
  const [loadFailed, setLoadFailed] = useState(false)
  const [actionError, setActionError] = useState<string | null>(null)
  const [refreshing, setRefreshing] = useState(false)

  const loadCourses = useCallback(async () => {
    try {
      const result = await getCourses()
      setCourses(result.courses)
      setLoadFailed(false)
    } catch {
      setLoadFailed(true)
    }
  }, [])

  useEffect(() => {
    void loadCourses()
  }, [loadCourses])

  const handleRefresh = useCallback(async () => {
    setRefreshing(true)
    setActionError(null)
    try {
      await Promise.all([refresh(), loadCourses()])
    } finally {
      setRefreshing(false)
    }
  }, [loadCourses, refresh])

  const visibleLectures = useMemo(
    () => (activeCourse ? lectures.filter((lecture) => lecture.courseId === activeCourse) : lectures),
    [activeCourse, lectures],
  )
  const courseTitle = courses.find((course) => course.id === activeCourse)?.name

  const compilationFailedLectures = useMemo(
    () =>
      visibleLectures.filter(
        (lecture) => lecture.status === 'failed' && (lecture.compilerErrors?.length ?? 0) > 0,
      ),
    [visibleLectures],
  )

  return (
    <div className="min-h-dvh bg-[#09090b] text-foreground">
      <header className="border-b border-white/10">
        <div className="mx-auto flex h-16 max-w-4xl items-center justify-between gap-3 px-6">
          <div className="flex items-center gap-3">
            <div className="flex size-8 items-center justify-center rounded-lg bg-gradient-to-br from-amber-400 via-orange-500 to-rose-600 text-white shadow-sm shadow-orange-950/40">
              <Bird className="size-4" strokeWidth={2.25} />
            </div>
            <h1 className="text-sm font-semibold tracking-tight">Nestor</h1>
          </div>

          <div className="flex items-center gap-2 text-[11px]">
            <Link
              href="/admin"
              className="inline-flex items-center gap-1.5 rounded-full border border-white/10 bg-white/[0.03] px-2.5 py-1 text-zinc-300 transition-colors hover:border-white/20 hover:bg-white/[0.07] hover:text-white"
            >
              <ShieldCheck className="size-3" />
              Admin
            </Link>
            {!isOnline ? (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-destructive/30 bg-destructive/10 px-2.5 py-1 text-red-200">
                <WifiOff className="size-3" />
                Offline
              </span>
            ) : wsStatus === 'connected' ? (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-success/30 bg-success/10 px-2.5 py-1 text-success">
                <span className="size-1.5 rounded-full bg-success" />
                WebSocket Live
              </span>
            ) : wsStatus === 'connecting' ? (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-primary/30 bg-primary/10 px-2.5 py-1 text-primary">
                <LoaderCircle className="size-3 animate-spin" />
                Connecting stream…
              </span>
            ) : wsStatus === 'reconnecting' ? (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-warning/30 bg-warning/10 px-2.5 py-1 text-amber-200">
                <LoaderCircle className="size-3 animate-spin" />
                Reconnecting ({wsReconnectAttempt}/{wsMaxReconnectAttempts})…
              </span>
            ) : wsStatus === 'disconnected' ? (
              <button
                type="button"
                onClick={reconnectStreams}
                className="inline-flex items-center gap-1.5 rounded-full border border-destructive/30 bg-destructive/10 px-2.5 py-1 text-red-200 hover:bg-destructive/20"
              >
                <WifiOff className="size-3" />
                Stream Disconnected · Reconnect
              </button>
            ) : (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-white/10 bg-white/[0.03] px-2.5 py-1 text-zinc-400">
                <Wifi className="size-3" />
                Stream Idle
              </span>
            )}
          </div>
        </div>
      </header>

      <main className="mx-auto flex max-w-4xl flex-col gap-8 px-6 py-8">
        {!isOnline && (
          <div
            role="alert"
            className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-warning/30 bg-warning/10 px-4 py-3 text-xs text-amber-100"
          >
            <span className="flex items-center gap-2">
              <WifiOff className="size-4 shrink-0 text-warning" />
              Network connection lost. Live WebSocket telemetry and uploads are paused until connectivity returns.
            </span>
            <Button
              type="button"
              size="xs"
              variant="outline"
              onClick={() => void handleRefresh()}
              className="border-warning/40 text-amber-100 hover:bg-warning/15"
            >
              Retry Connection
            </Button>
          </div>
        )}

        <UploadZone
          courses={courses}
          defaultCourseId={activeCourse ?? courses[0]?.id ?? ''}
          disabled={!isOnline}
          onUpload={upload}
        />

        <section aria-labelledby="pipeline-heading" className="flex flex-col gap-4">
          <div className="flex flex-wrap items-end justify-between gap-3">
            <div>
              <div className="flex flex-wrap items-baseline gap-2">
                <h2 id="pipeline-heading" className="text-sm font-medium">
                  Recent Processing Pipelines
                </h2>
                <span className="text-xs text-muted-foreground">
                  {visibleLectures.length} {courseTitle ? `in ${courseTitle}` : 'total'}
                </span>
              </div>
              <p className="mt-1 text-xs text-muted-foreground">
                Track each recording from preprocessing and drafting through verified LaTeX export.
              </p>
            </div>
            <div className="flex items-center gap-2">
              {(wsStatus === 'reconnecting' || wsStatus === 'disconnected') && isOnline && (
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  onClick={reconnectStreams}
                  className="h-7 gap-1.5 text-xs"
                >
                  <Wifi className="size-3.5" />
                  Reconnect Stream
                </Button>
              )}
              <Button
                type="button"
                variant="ghost"
                size="sm"
                disabled={refreshing}
                onClick={() => void handleRefresh()}
                className="h-7 gap-1.5 text-xs text-muted-foreground"
              >
                <RefreshCw className={cn('size-3.5', refreshing && 'animate-spin')} />
                Refresh
              </Button>
            </div>
          </div>

          <div aria-label="Filter lectures by course" className="flex gap-2 overflow-x-auto pb-1">
            {[{ id: null, name: 'All' }, ...courses].map((course) => {
              const isActive = activeCourse === course.id
              return (
                <button
                  key={course.id ?? 'all'}
                  type="button"
                  aria-pressed={isActive}
                  onClick={() => setActiveCourse(course.id)}
                  className={cn(
                    'shrink-0 rounded-full border px-3.5 py-1.5 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#1e88e5] focus-visible:ring-offset-2 focus-visible:ring-offset-[#09090b]',
                    isActive
                      ? 'border-[#1e88e5] bg-[#1e88e5] text-white'
                      : 'border-white/10 bg-white/[0.03] text-zinc-400 hover:border-white/20 hover:bg-white/[0.07] hover:text-white',
                  )}
                >
                  {course.name}
                </button>
              )
            })}
          </div>

          {(error || loadFailed) && (
            <div
              role="alert"
              className="flex flex-wrap items-center justify-between gap-3 rounded-md border border-destructive/25 bg-destructive/5 px-3 py-2.5 text-xs text-red-200"
            >
              <span className="flex items-center gap-2">
                <CircleAlert className="size-4 shrink-0 text-destructive" />
                {error || 'Course list could not be refreshed from backend.'}
              </span>
              <Button
                type="button"
                size="xs"
                variant="outline"
                onClick={() => void handleRefresh()}
                className="border-destructive/30 text-red-100 hover:bg-destructive/15"
              >
                Retry
              </Button>
            </div>
          )}

          {wsError && isOnline && (
            <div
              role="status"
              className="flex flex-wrap items-center justify-between gap-3 rounded-md border border-warning/25 bg-warning/5 px-3 py-2 text-xs text-amber-200"
            >
              <span>{wsError}</span>
              <Button
                type="button"
                size="xs"
                variant="outline"
                onClick={reconnectStreams}
                className="border-warning/35 text-amber-100 hover:bg-warning/15"
              >
                Reconnect Now
              </Button>
            </div>
          )}

          {actionError && (
            <div
              role="alert"
              className="flex items-center justify-between gap-3 rounded-md border border-destructive/30 bg-destructive/10 px-3 py-2 text-xs text-red-200"
            >
              <span className="flex items-center gap-2">
                <CircleAlert className="size-4 shrink-0 text-destructive" />
                {actionError}
              </span>
              <button
                type="button"
                aria-label="Dismiss error"
                onClick={() => setActionError(null)}
                className="rounded p-0.5 text-red-300 hover:bg-destructive/20"
              >
                <X className="size-3.5" />
              </button>
            </div>
          )}

          {compilationFailedLectures.length > 0 && (
            <div
              role="alert"
              className="rounded-lg border border-destructive/30 bg-destructive/5 p-3.5 text-xs"
            >
              <div className="flex items-center gap-2 font-medium text-red-200">
                <CircleAlert className="size-4 shrink-0 text-destructive" />
                <span>
                  {compilationFailedLectures.length} lecture
                  {compilationFailedLectures.length === 1 ? '' : 's'} failed LaTeX compilation
                </span>
              </div>
              <ul className="mt-2 flex flex-col gap-1.5">
                {compilationFailedLectures.map((lecture) => {
                  const firstDiag = lecture.compilerErrors?.[0]
                  return (
                    <li
                      key={lecture.id}
                      className="flex flex-wrap items-center justify-between gap-2 rounded border border-destructive/20 bg-zinc-950/60 px-2.5 py-1.5"
                    >
                      <div className="min-w-0 flex-1">
                        <span className="font-medium text-zinc-100">{lecture.title}</span>
                        {firstDiag && (
                          <span className="ml-2 text-red-300">
                            {firstDiag.line !== null ? `Line ${firstDiag.line}: ` : ''}
                            {firstDiag.message}
                          </span>
                        )}
                      </div>
                      <div className="flex items-center gap-2">
                        <Link
                          href={`/lectures/${encodeURIComponent(lecture.id)}`}
                          className={cn(
                            buttonVariants({ variant: 'outline', size: 'xs' }),
                            'border-destructive/30 text-red-100 hover:bg-destructive/15',
                          )}
                        >
                          Inspect Diagnostics
                        </Link>
                      </div>
                    </li>
                  )
                })}
              </ul>
            </div>
          )}

          {loading ? (
            <div className="flex items-center justify-center gap-2 rounded-lg border border-dashed py-12 text-sm text-muted-foreground">
              <LoaderCircle className="size-4 animate-spin" />
              Loading lecture jobs…
            </div>
          ) : visibleLectures.length ? (
            <ul className="flex flex-col gap-2">
              {visibleLectures.map((lecture) => (
                <li key={lecture.id}>
                  <PipelineCard
                    lecture={lecture}
                    course={courses.find((course) => course.id === lecture.courseId)}
                    onRetry={retry}
                    onReplace={replace}
                    onCancel={cancel}
                    onDelete={remove}
                    onDownload={downloadLecturePdf}
                    onActionError={setActionError}
                  />
                </li>
              ))}
            </ul>
          ) : (
            <div className="rounded-lg border border-dashed px-4 py-12 text-center">
              <Activity className="mx-auto size-5 text-muted-foreground" />
              <p className="mt-3 text-sm font-medium">No lectures here yet</p>
              <p className="mt-1 text-xs text-muted-foreground">
                Upload a lecture to see its processing pipeline.
              </p>
              <a href="#upload-heading" className="mt-3 inline-flex items-center gap-1 text-xs text-primary">
                Upload a lecture <ArrowUpRight className="size-3" />
              </a>
            </div>
          )}
        </section>

        <p className="text-center text-[11px] text-muted-foreground">
          {wsStatus === 'reconnecting'
            ? `WebSocket stream reconnecting (attempt ${wsReconnectAttempt}/${wsMaxReconnectAttempts})…`
            : wsStatus === 'disconnected'
              ? 'Live WebSocket stream disconnected. Use Reconnect Stream or Refresh to resync.'
              : 'Live pipeline updates stream automatically via WebSocket.'}
        </p>
      </main>
    </div>
  )
}

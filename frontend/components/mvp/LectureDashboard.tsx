'use client'

import { useEffect, useState } from 'react'
import { Activity, ArrowUpRight, Bird, LoaderCircle, RefreshCw } from 'lucide-react'
import { Button } from '@/components/ui/button'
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
  const { lectures, loading, error, refresh, upload, retry, replace } = useLectures()
  const [courses, setCourses] = useState<Course[]>(DEFAULT_COURSES)
  const [activeCourse, setActiveCourse] = useState<string | null>(null)
  const [loadFailed, setLoadFailed] = useState(false)
  useEffect(() => { void getCourses().then((result) => setCourses(result.courses)).catch(() => setLoadFailed(true)) }, [])
  const visibleLectures = activeCourse ? lectures.filter((lecture) => lecture.courseId === activeCourse) : lectures
  const courseTitle = courses.find((course) => course.id === activeCourse)?.name

  return <div className="min-h-dvh bg-[#09090b] text-foreground">
    <header className="border-b border-white/10">
      <div className="mx-auto flex h-16 max-w-4xl items-center gap-3 px-6">
        <div className="flex size-8 items-center justify-center rounded-lg bg-gradient-to-br from-amber-400 via-orange-500 to-rose-600 text-white shadow-sm shadow-orange-950/40"><Bird className="size-4" strokeWidth={2.25} /></div>
        <h1 className="text-sm font-semibold tracking-tight">Nestor</h1>
      </div>
    </header>
    <main className="mx-auto flex max-w-4xl flex-col gap-8 px-6 py-8">
      <UploadZone courses={courses} defaultCourseId={activeCourse ?? courses[0]?.id ?? ''} onUpload={upload} />
      <section aria-labelledby="pipeline-heading" className="flex flex-col gap-4">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <div className="flex flex-wrap items-baseline gap-2"><h2 id="pipeline-heading" className="text-sm font-medium">Recent Processing Pipelines</h2><span className="text-xs text-muted-foreground">{visibleLectures.length} {courseTitle ? `in ${courseTitle}` : 'total'}</span></div>
            <p className="mt-1 text-xs text-muted-foreground">Track each recording from preprocessing and drafting through verified LaTeX export.</p>
          </div>
          <Button variant="ghost" size="sm" onClick={() => void refresh()} className="h-7 gap-1.5 text-xs text-muted-foreground"><RefreshCw className="size-3.5" />Refresh</Button>
        </div>
        <div aria-label="Filter lectures by course" className="flex gap-2 overflow-x-auto pb-1">
          {[{ id: null, name: 'All' }, ...courses].map((course) => {
            const isActive = activeCourse === course.id
            return <button key={course.id ?? 'all'} type="button" aria-pressed={isActive} onClick={() => setActiveCourse(course.id)} className={cn('shrink-0 rounded-full border px-3.5 py-1.5 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#1e88e5] focus-visible:ring-offset-2 focus-visible:ring-offset-[#09090b]', isActive ? 'border-[#1e88e5] bg-[#1e88e5] text-white' : 'border-white/10 bg-white/[0.03] text-zinc-400 hover:border-white/20 hover:bg-white/[0.07] hover:text-white')}>
              {course.name}
            </button>
          })}
        </div>
        {(error || loadFailed) && <p role="alert" className="rounded-md border border-destructive/20 bg-destructive/5 px-3 py-2 text-xs text-red-300">{error || 'Course list could not be refreshed.'}</p>}
        {loading ? <div className="flex items-center justify-center gap-2 rounded-lg border border-dashed py-12 text-sm text-muted-foreground"><LoaderCircle className="size-4 animate-spin" />Loading lecture jobs…</div> : visibleLectures.length ? <ul className="flex flex-col gap-2">{visibleLectures.map((lecture) => <li key={lecture.id}><PipelineCard lecture={lecture} course={courses.find((course) => course.id === lecture.courseId)} onRetry={retry} onReplace={replace} onDownload={downloadLecturePdf} /></li>)}</ul> : <div className="rounded-lg border border-dashed px-4 py-12 text-center"><Activity className="mx-auto size-5 text-muted-foreground" /><p className="mt-3 text-sm font-medium">No lectures here yet</p><p className="mt-1 text-xs text-muted-foreground">Upload a lecture to see its processing pipeline.</p><a href="#upload-heading" className="mt-3 inline-flex items-center gap-1 text-xs text-primary">Upload a lecture <ArrowUpRight className="size-3" /></a></div>}
      </section>
      <p className="text-center text-[11px] text-muted-foreground">Live pipeline updates stream automatically via WebSocket.</p>
    </main>
  </div>
}

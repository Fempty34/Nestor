'use client'

import { useRef, useState, type DragEvent, type FormEvent } from 'react'
import { FileVideo2, LoaderCircle, UploadCloud, X } from 'lucide-react'
import { Button } from '@/components/ui/button'
import type { Course, UploadLecturePayload } from '@/types/lecture'
import { cn } from '@/lib/utils'

type Props = { courses: Course[]; defaultCourseId: string; disabled?: boolean; onUpload: (payload: UploadLecturePayload) => Promise<unknown>; onCourseChange?: (courseId: string) => void }

const SUPPORTED_VIDEO_EXTENSIONS = /\.(mp4|mkv|mov|webm)$/i

export function UploadZone({ courses, defaultCourseId, disabled = false, onUpload, onCourseChange }: Props) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [file, setFile] = useState<File | null>(null)
  const [courseId, setCourseId] = useState(defaultCourseId || courses[0]?.id || '')
  const [busy, setBusy] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const chooseFile = (candidate?: File) => {
    if (!candidate) return
    if (!SUPPORTED_VIDEO_EXTENSIONS.test(candidate.name)) {
      setError('Choose an MP4, MKV, MOV, or WEBM video file.')
      return
    }
    setError(null)
    setFile(candidate)
  }

  const submit = async (event: FormEvent) => {
    event.preventDefault()
    setError(null)
    if (disabled) return setError('Cannot upload while offline. Restore network connection first.')
    if (!courseId) return setError('Choose a course before uploading.')
    if (!file) return setError('Choose a video file to upload.')

    setBusy(true)
    try {
      await onUpload({ courseId, file })
      setFile(null)
      if (inputRef.current) inputRef.current.value = ''
    } catch (err) {
      setError(
        err instanceof Error && err.message
          ? err.message
          : 'Upload could not be started. Please try again.',
      )
    } finally {
      setBusy(false)
    }
  }

  const drop = (event: DragEvent<HTMLLabelElement>) => {
    event.preventDefault()
    setDragging(false)
    chooseFile(event.dataTransfer.files?.[0])
  }

  return <section aria-labelledby="upload-heading" className="rounded-lg border bg-card">
    <form onSubmit={submit}>
      <div className="flex flex-col gap-3 border-b px-4 py-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 id="upload-heading" className="text-[13px] font-medium">Upload a lecture</h2>
          <p className="text-xs text-muted-foreground">Add a recording to start transcription and LaTeX processing.</p>
        </div>
        <div className="flex items-center gap-2">
          <label className="sr-only" htmlFor="course-select">Course</label>
          <select id="course-select" value={courseId} onChange={(event) => { setCourseId(event.target.value); onCourseChange?.(event.target.value) }} className="h-8 max-w-[200px] rounded-md border border-input bg-background px-2.5 text-xs text-foreground outline-none focus:ring-2 focus:ring-ring">
            {courses.map((course) => <option key={course.id} value={course.id}>{course.name}</option>)}
          </select>
        </div>
      </div>
      <div className="p-4">
        {file ? <div className="flex items-center gap-3 rounded-md border border-primary/30 bg-primary/5 px-4 py-4">
          <FileVideo2 className="size-5 text-primary" />
          <div className="min-w-0 flex-1">
            <p className="truncate text-[13px] font-medium">{file.name}</p>
            <p className="text-xs text-muted-foreground">{(file.size / 1024 / 1024).toFixed(1)} MB · ready to upload</p>
          </div>
          <Button type="button" variant="ghost" size="icon-sm" aria-label="Remove selected file" onClick={() => { setFile(null); if (inputRef.current) inputRef.current.value = '' }}>
            <X className="size-4" />
          </Button>
        </div> : <label htmlFor="mvp-lecture-file" onDragOver={(event) => { event.preventDefault(); setDragging(true) }} onDragLeave={() => setDragging(false)} onDrop={drop} className={cn('flex cursor-pointer flex-col items-center justify-center gap-2 rounded-md border border-dashed border-foreground/15 px-4 py-7 text-center transition-colors hover:border-foreground/30 hover:bg-foreground/[0.02] has-[:focus-visible]:ring-2 has-[:focus-visible]:ring-ring', dragging && 'border-primary bg-primary/5')}>
          <UploadCloud className="size-5 text-muted-foreground" />
          <p className="text-[13px]"><span className="font-medium">Drop your lecture recording</span> <span className="text-muted-foreground">or browse files</span></p>
          <p className="font-mono text-[11px] text-muted-foreground">MP4, MKV, MOV, or WEBM video</p>
          <input ref={inputRef} id="mvp-lecture-file" type="file" accept=".mp4,.mkv,.mov,.webm,video/mp4,video/x-matroska,video/quicktime,video/webm" className="sr-only" onChange={(event) => chooseFile(event.target.files?.[0])} />
        </label>}
        <div className="mt-3 flex min-h-8 items-center justify-between gap-3">
          <p role="alert" className="text-xs text-destructive">{error}</p>
          <Button type="submit" size="sm" disabled={disabled || busy || !file || !courseId}>
            {busy && <LoaderCircle className="size-3.5 animate-spin" />}
            {busy ? 'Starting…' : 'Start processing'}
          </Button>
        </div>
      </div>
    </form>
  </section>
}

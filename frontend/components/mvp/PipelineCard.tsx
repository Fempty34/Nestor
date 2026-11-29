'use client'

import { useRef, useState } from 'react'
import { Check, ChevronDown, CircleAlert, Clock3, FileDown, FileVideo2, LoaderCircle, RotateCw } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'
import type { Course, LectureJob } from '@/types/lecture'

type Props = { lecture: LectureJob; course?: Course; onRetry: (id: string) => Promise<void>; onReplace: (id: string, file: File) => Promise<void>; onDownload: (id: string) => Promise<void> }
const statusText = { processing: 'Processing', completed: 'Completed', failed: 'Failed' }

export function PipelineCard({ lecture, course, onRetry, onReplace, onDownload }: Props) {
  const fileInput = useRef<HTMLInputElement>(null)
  const [open, setOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const [downloading, setDownloading] = useState(false)
  const statusStyle = lecture.status === 'completed' ? 'border-success/25 bg-success/10 text-success' : lecture.status === 'failed' ? 'border-destructive/25 bg-destructive/10 text-destructive' : 'border-primary/25 bg-primary/10 text-primary'
  const handleRetry = async () => { setBusy(true); try { await onRetry(lecture.id) } finally { setBusy(false) } }
  const handleReplace = async (file?: File) => { if (!file) return; setBusy(true); try { await onReplace(lecture.id, file) } finally { setBusy(false) } }
  const handleDownload = async () => { setDownloading(true); try { await onDownload(lecture.id) } finally { setDownloading(false) } }
  return <article className={cn('overflow-hidden rounded-lg border bg-card', lecture.status === 'failed' && 'border-destructive/25')}>
    <div className="flex flex-wrap items-center gap-3 px-4 py-3.5"><button type="button" aria-expanded={open} onClick={() => setOpen((value) => !value)} className="flex min-w-0 flex-1 items-center gap-3 text-left"><ChevronDown className={cn('size-4 shrink-0 text-zinc-500 transition-transform', !open && '-rotate-90')} /><span className="truncate text-[13px] font-medium">{lecture.title}</span><span className="hidden rounded border border-border px-1.5 py-0.5 text-[11px] text-muted-foreground sm:inline">{course?.name ?? 'Course'}</span><span className={cn('ml-auto inline-flex shrink-0 items-center gap-1.5 rounded-full border px-2 py-0.5 text-[11px] font-medium', statusStyle)}>{lecture.status === 'processing' ? <LoaderCircle className="size-3 animate-spin" /> : lecture.status === 'failed' ? <CircleAlert className="size-3" /> : <Check className="size-3" />}{statusText[lecture.status]}</span></button>
      {lecture.status === 'completed' && <Button size="sm" disabled={downloading} onClick={() => void handleDownload()} className="h-8 shrink-0 gap-1.5 text-xs"><FileDown className="size-4" />Download PDF</Button>}
    </div>
    {lecture.status === 'processing' && <div className="h-1 bg-secondary"><div className="progress-shimmer relative h-full rounded-r-full bg-primary transition-[width] duration-700" style={{ width: `${lecture.progress}%` }} role="progressbar" aria-label={`${lecture.title} processing`} aria-valuemin={0} aria-valuemax={100} aria-valuenow={lecture.progress} /></div>}
    {open && <div className="border-t px-5 py-4 sm:pl-11"><ol className="grid gap-4 sm:grid-cols-3">{lecture.steps.map((step) => <li key={step.id} className="flex items-center gap-2.5"><span className={cn('flex size-6 shrink-0 items-center justify-center rounded-full border', step.status === 'completed' && 'border-success/30 bg-success/10 text-success', step.status === 'processing' && 'border-primary/30 bg-primary/10 text-primary', step.status === 'failed' && 'border-destructive/30 bg-destructive/10 text-destructive', step.status === 'pending' && 'border-border text-muted-foreground')}>{step.status === 'completed' ? <Check className="size-3.5" /> : step.status === 'processing' ? <LoaderCircle className="size-3.5 animate-spin" /> : step.status === 'failed' ? <CircleAlert className="size-3.5" /> : <Clock3 className="size-3.5" />}</span><div className="min-w-0"><p className="truncate text-xs font-medium">{step.label}</p><p className="text-[11px] capitalize text-muted-foreground">{step.status === 'processing' ? `${step.progress}%` : step.status}</p></div></li>)}</ol>
      {lecture.status === 'failed' && <div className="mt-4 flex flex-col gap-3 rounded-md border border-destructive/20 bg-destructive/5 p-3 sm:flex-row sm:items-center"><p className="flex flex-1 items-start gap-2 text-xs text-red-200"><CircleAlert className="mt-0.5 size-4 shrink-0 text-destructive" />{lecture.error || 'Processing failed. Try again or replace the source video.'}</p><div className="flex gap-2"><Button size="sm" variant="outline" disabled={busy} onClick={handleRetry} className="h-7 gap-1.5 text-xs"><RotateCw className={cn('size-3.5', busy && 'animate-spin')} />Retry</Button><Button size="sm" variant="ghost" disabled={busy} onClick={() => fileInput.current?.click()} className="h-7 gap-1.5 text-xs"><FileVideo2 className="size-3.5" />Replace</Button><input ref={fileInput} type="file" accept=".mp4,.mkv,.mov,.webm,video/mp4,video/x-matroska,video/quicktime,video/webm" className="sr-only" aria-label={`Replace source for ${lecture.title}`} onChange={(event) => { void handleReplace(event.target.files?.[0]); event.target.value = '' }} /></div></div>}
      <p className="mt-4 truncate font-mono text-[11px] text-muted-foreground">{lecture.sourceName}</p>
    </div>}
  </article>
}

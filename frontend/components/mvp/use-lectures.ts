'use client'

import { useCallback, useEffect, useState } from 'react'
import { getLectures, replaceLecture, retryLecture, uploadLecture } from '@/lib/api-client'
import type { LectureJob, UploadLecturePayload } from '@/types/lecture'

export function useLectures() {
  const [lectures, setLectures] = useState<LectureJob[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const refresh = useCallback(async () => {
    try { const result = await getLectures(); setLectures(result.lectures); setError(null) }
    catch { setError('Could not refresh lecture jobs.'); }
    finally { setLoading(false) }
  }, [])
  const hasActiveJobs = lectures.some((lecture) => lecture.status === 'processing')
  useEffect(() => { void refresh(); if (!hasActiveJobs) return; const timer = window.setInterval(() => void refresh(), 2500); return () => window.clearInterval(timer) }, [refresh, hasActiveJobs])
  const upload = useCallback(async (payload: UploadLecturePayload) => { const { job } = await uploadLecture(payload); setLectures((current) => [job, ...current.filter((item) => item.id !== job.id)]); return job }, [])
  const retry = useCallback(async (id: string) => { const { job } = await retryLecture(id); setLectures((current) => current.map((item) => item.id === id ? job : item)) }, [])
  const replace = useCallback(async (id: string, file: File) => { const formData = new FormData(); formData.append('file', file); const { job } = await replaceLecture(id, formData); setLectures((current) => current.map((item) => item.id === id ? job : item)) }, [])
  return { lectures, loading, error, refresh, upload, retry, replace }
}

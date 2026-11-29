'use client'

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  TERMINAL_LECTURE_STATUSES,
  applyStreamEvent,
  getLectures,
  mapSessionDetailToLectureJob,
  replaceLecture,
  retryLecture,
  submitSessionOverrides,
  subscribeToSessionEvents,
  uploadLecture,
} from '@/lib/api-client'
import type { LectureJob, SessionOverrideRequestDto, UploadLecturePayload } from '@/types/lecture'

const WS_RECONNECT_DELAY_MS = 3000

export function useLectures() {
  const [lectures, setLectures] = useState<LectureJob[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const subscriptionsRef = useRef<Map<string, () => void>>(new Map())
  const reconnectTimersRef = useRef<Map<string, number>>(new Map())
  const activeIdsRef = useRef<Set<string>>(new Set())

  const clearReconnectTimer = useCallback((sessionId: string) => {
    const timer = reconnectTimersRef.current.get(sessionId)
    if (timer !== undefined) {
      window.clearTimeout(timer)
      reconnectTimersRef.current.delete(sessionId)
    }
  }, [])

  const unsubscribeSession = useCallback(
    (sessionId: string) => {
      clearReconnectTimer(sessionId)
      const cleanup = subscriptionsRef.current.get(sessionId)
      if (cleanup) {
        subscriptionsRef.current.delete(sessionId)
        cleanup()
      }
    },
    [clearReconnectTimer],
  )

  const subscribeSession = useCallback(
    (sessionId: string) => {
      if (subscriptionsRef.current.has(sessionId)) return
      clearReconnectTimer(sessionId)

      const cleanup = subscribeToSessionEvents(sessionId, {
        onEvent: (event) => {
          setLectures((current) =>
            current.map((item) => (item.id === sessionId ? applyStreamEvent(item, event) : item)),
          )
        },
        onError: (message) => {
          setError(message)
        },
        onClose: (clean) => {
          subscriptionsRef.current.delete(sessionId)
          if (!clean && activeIdsRef.current.has(sessionId)) {
            const timer = window.setTimeout(() => {
              reconnectTimersRef.current.delete(sessionId)
              if (activeIdsRef.current.has(sessionId)) {
                subscribeSession(sessionId)
              }
            }, WS_RECONNECT_DELAY_MS)
            reconnectTimersRef.current.set(sessionId, timer)
          }
        },
      })

      subscriptionsRef.current.set(sessionId, cleanup)
    },
    [clearReconnectTimer],
  )

  const refresh = useCallback(async () => {
    try {
      const result = await getLectures()
      setLectures((previous) => {
        const previousMap = new Map(previous.map((item) => [item.id, item]))
        return result.lectures.map((incoming) => {
          const prev = previousMap.get(incoming.id)
          if (!prev) return incoming
          return {
            ...incoming,
            activityLog:
              incoming.activityLog.length > 0 ? incoming.activityLog : prev.activityLog,
          }
        })
      })
      setError(null)
    } catch {
      setError('Could not refresh lecture jobs.')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void refresh()
  }, [refresh])

  const activeSessionIdsKey = useMemo(
    () =>
      lectures
        .filter((lecture) => !TERMINAL_LECTURE_STATUSES.has(lecture.status))
        .map((lecture) => lecture.id)
        .sort()
        .join(','),
    [lectures],
  )

  useEffect(() => {
    const nextActiveIds = new Set(activeSessionIdsKey ? activeSessionIdsKey.split(',') : [])
    activeIdsRef.current = nextActiveIds

    for (const existingId of Array.from(subscriptionsRef.current.keys())) {
      if (!nextActiveIds.has(existingId)) {
        unsubscribeSession(existingId)
      }
    }
    for (const timerId of Array.from(reconnectTimersRef.current.keys())) {
      if (!nextActiveIds.has(timerId)) {
        clearReconnectTimer(timerId)
      }
    }
    for (const activeId of nextActiveIds) {
      subscribeSession(activeId)
    }
  }, [activeSessionIdsKey, clearReconnectTimer, subscribeSession, unsubscribeSession])

  useEffect(() => {
    const subscriptions = subscriptionsRef.current
    const timers = reconnectTimersRef.current
    return () => {
      activeIdsRef.current.clear()
      for (const timer of timers.values()) {
        window.clearTimeout(timer)
      }
      timers.clear()
      for (const cleanup of subscriptions.values()) {
        cleanup()
      }
      subscriptions.clear()
    }
  }, [])

  const upload = useCallback(async (payload: UploadLecturePayload) => {
    const { job } = await uploadLecture(payload)
    setLectures((current) => [job, ...current.filter((item) => item.id !== job.id)])
    return job
  }, [])

  const retry = useCallback(async (id: string) => {
    const { job } = await retryLecture(id)
    setLectures((current) =>
      current.map((item) =>
        item.id === id
          ? {
              ...job,
              activityLog: job.activityLog.length > 0 ? job.activityLog : item.activityLog,
            }
          : item,
      ),
    )
  }, [])

  const approve = useCallback(
    async (id: string, overrides: SessionOverrideRequestDto = { approved: true, resume: true }) => {
      const updatedDto = await submitSessionOverrides(id, overrides)
      setLectures((current) =>
        current.map((item) => (item.id === id ? mapSessionDetailToLectureJob(updatedDto, item) : item)),
      )
    },
    [],
  )

  const replace = useCallback(async (id: string, file: File) => {
    const formData = new FormData()
    formData.append('file', file)
    const { job } = await replaceLecture(id, formData)
    setLectures((current) =>
      current.map((item) =>
        item.id === id
          ? {
              ...job,
              activityLog: job.activityLog.length > 0 ? job.activityLog : item.activityLog,
            }
          : item,
      ),
    )
  }, [])

  return { lectures, loading, error, refresh, upload, retry, approve, replace }
}

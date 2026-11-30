'use client'

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  TERMINAL_LECTURE_STATUSES,
  applyStreamEvent,
  cancelLecture,
  deleteLecture,
  getLectures,
  getSessionDetail,
  mapSessionDetailToLectureJob,
  replaceLecture,
  retryLecture,
  submitSessionOverrides,
  subscribeToSessionEvents,
  uploadLecture,
} from '@/lib/api-client'
import type { LectureJob, SessionOverrideRequestDto, UploadLecturePayload } from '@/types/lecture'

const WS_RECONNECT_BASE_MS = 1500
const WS_RECONNECT_MAX_MS = 15000
const WS_MAX_RECONNECT_ATTEMPTS = 5
const WS_CLOSE_SESSION_NOT_FOUND = 4404

export type WebSocketConnectionState =
  | 'idle'
  | 'connecting'
  | 'connected'
  | 'reconnecting'
  | 'disconnected'

export function useLectures() {
  const [lectures, setLectures] = useState<LectureJob[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [wsError, setWsError] = useState<string | null>(null)
  const [isOnline, setIsOnline] = useState<boolean>(true)
  const [wsStateBySession, setWsStateBySession] = useState<
    Record<string, WebSocketConnectionState>
  >({})
  const [wsReconnectAttempt, setWsReconnectAttempt] = useState(0)

  const subscriptionsRef = useRef<Map<string, () => void>>(new Map())
  const reconnectTimersRef = useRef<Map<string, number>>(new Map())
  const reconnectAttemptsRef = useRef<Map<string, number>>(new Map())
  const activeIdsRef = useRef<Set<string>>(new Set())

  const updateMaxReconnectAttempt = useCallback(() => {
    let maxAttempt = 0
    for (const count of reconnectAttemptsRef.current.values()) {
      if (count > maxAttempt) maxAttempt = count
    }
    setWsReconnectAttempt(maxAttempt)
  }, [])

  const setSessionWsState = useCallback(
    (sessionId: string, state: WebSocketConnectionState | null) => {
      setWsStateBySession((prev) => {
        if (state === null) {
          if (!(sessionId in prev)) return prev
          const next = { ...prev }
          delete next[sessionId]
          return next
        }
        if (prev[sessionId] === state) return prev
        return { ...prev, [sessionId]: state }
      })
    },
    [],
  )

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
      reconnectAttemptsRef.current.delete(sessionId)
      updateMaxReconnectAttempt()
      setSessionWsState(sessionId, null)
      const cleanup = subscriptionsRef.current.get(sessionId)
      if (cleanup) {
        subscriptionsRef.current.delete(sessionId)
        cleanup()
      }
    },
    [clearReconnectTimer, setSessionWsState, updateMaxReconnectAttempt],
  )

  const syncSessionAfterReconnect = useCallback(async (sessionId: string) => {
    try {
      const detail = await getSessionDetail(sessionId)
      setLectures((current) =>
        current.map((item) =>
          item.id === sessionId ? mapSessionDetailToLectureJob(detail, item) : item,
        ),
      )
    } catch {
      // Ignore sync errors here; the active WebSocket stream still delivers replay/live events.
    }
  }, [])

  const subscribeSession = useCallback(
    (sessionId: string) => {
      if (subscriptionsRef.current.has(sessionId)) return
      if (typeof navigator !== 'undefined' && !navigator.onLine) {
        setSessionWsState(sessionId, 'disconnected')
        return
      }
      clearReconnectTimer(sessionId)

      const priorAttempt = reconnectAttemptsRef.current.get(sessionId) ?? 0
      setSessionWsState(sessionId, priorAttempt > 0 ? 'reconnecting' : 'connecting')

      const cleanup = subscribeToSessionEvents(sessionId, {
        onOpen: () => {
          const hadReconnect = (reconnectAttemptsRef.current.get(sessionId) ?? 0) > 0
          reconnectAttemptsRef.current.set(sessionId, 0)
          updateMaxReconnectAttempt()
          setSessionWsState(sessionId, 'connected')
          setWsError(null)
          if (hadReconnect) {
            void syncSessionAfterReconnect(sessionId)
          }
        },
        onEvent: (event) => {
          if (event.type === 'error' && event.code === 'session_not_found') {
            reconnectAttemptsRef.current.set(sessionId, WS_MAX_RECONNECT_ATTEMPTS)
            setWsError(event.detail || 'Session no longer exists on the server.')
          }
          setLectures((current) =>
            current.map((item) => (item.id === sessionId ? applyStreamEvent(item, event) : item)),
          )
        },
        onError: (message) => {
          setWsError(message)
        },
        onClose: (clean, code) => {
          subscriptionsRef.current.delete(sessionId)
          if (code === WS_CLOSE_SESSION_NOT_FOUND) {
            reconnectAttemptsRef.current.delete(sessionId)
            updateMaxReconnectAttempt()
            setSessionWsState(sessionId, 'disconnected')
            setWsError('Session was not found on the server. Refresh to sync jobs.')
            return
          }

          if (clean || !activeIdsRef.current.has(sessionId)) {
            reconnectAttemptsRef.current.delete(sessionId)
            updateMaxReconnectAttempt()
            setSessionWsState(sessionId, null)
            return
          }

          if (typeof navigator !== 'undefined' && !navigator.onLine) {
            setSessionWsState(sessionId, 'disconnected')
            setWsError('Network offline. WebSocket stream paused until connectivity returns.')
            return
          }

          const nextAttempt = (reconnectAttemptsRef.current.get(sessionId) ?? 0) + 1
          if (nextAttempt > WS_MAX_RECONNECT_ATTEMPTS) {
            setSessionWsState(sessionId, 'disconnected')
            setWsError(
              `WebSocket stream disconnected after ${WS_MAX_RECONNECT_ATTEMPTS} reconnect attempts.`,
            )
            return
          }

          reconnectAttemptsRef.current.set(sessionId, nextAttempt)
          updateMaxReconnectAttempt()
          setSessionWsState(sessionId, 'reconnecting')
          const delayMs = Math.min(
            WS_RECONNECT_BASE_MS * 2 ** (nextAttempt - 1),
            WS_RECONNECT_MAX_MS,
          )
          const timer = window.setTimeout(() => {
            reconnectTimersRef.current.delete(sessionId)
            if (activeIdsRef.current.has(sessionId)) {
              subscribeSession(sessionId)
            }
          }, delayMs)
          reconnectTimersRef.current.set(sessionId, timer)
        },
      })

      subscriptionsRef.current.set(sessionId, cleanup)
    },
    [clearReconnectTimer, setSessionWsState, syncSessionAfterReconnect, updateMaxReconnectAttempt],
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
    } catch (err) {
      setError(
        err instanceof Error && err.message
          ? `Could not refresh lecture jobs: ${err.message}`
          : 'Could not refresh lecture jobs.',
      )
    } finally {
      setLoading(false)
    }
  }, [])

  const reconnectStreams = useCallback(() => {
    setWsError(null)
    for (const activeId of activeIdsRef.current) {
      clearReconnectTimer(activeId)
      reconnectAttemptsRef.current.set(activeId, 0)
      const existingCleanup = subscriptionsRef.current.get(activeId)
      if (existingCleanup) {
        subscriptionsRef.current.delete(activeId)
        existingCleanup()
      }
      subscribeSession(activeId)
    }
    updateMaxReconnectAttempt()
    void refresh()
  }, [clearReconnectTimer, refresh, subscribeSession, updateMaxReconnectAttempt])

  useEffect(() => {
    void refresh()
  }, [refresh])

  useEffect(() => {
    setIsOnline(typeof navigator !== 'undefined' ? navigator.onLine : true)
    const handleOnline = () => {
      setIsOnline(true)
      setError(null)
      reconnectStreams()
    }
    const handleOffline = () => {
      setIsOnline(false)
      for (const timer of reconnectTimersRef.current.values()) {
        window.clearTimeout(timer)
      }
      reconnectTimersRef.current.clear()
      for (const activeId of activeIdsRef.current) {
        setSessionWsState(activeId, 'disconnected')
      }
      setWsError('Network connection lost. Waiting to reconnect…')
    }

    window.addEventListener('online', handleOnline)
    window.addEventListener('offline', handleOffline)
    return () => {
      window.removeEventListener('online', handleOnline)
      window.removeEventListener('offline', handleOffline)
    }
  }, [reconnectStreams, setSessionWsState])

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

  const wsStatus = useMemo<WebSocketConnectionState>(() => {
    const states = Object.values(wsStateBySession)
    if (states.length === 0) return 'idle'
    if (states.includes('reconnecting')) return 'reconnecting'
    if (states.includes('disconnected')) return 'disconnected'
    if (states.includes('connecting')) return 'connecting'
    return 'connected'
  }, [wsStateBySession])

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
        current.map((item) =>
          item.id === id ? mapSessionDetailToLectureJob(updatedDto, item) : item,
        ),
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

  const cancel = useCallback(
    async (id: string) => {
      const { job } = await cancelLecture(id)
      activeIdsRef.current.delete(id)
      unsubscribeSession(id)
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
    },
    [unsubscribeSession],
  )

  const remove = useCallback(
    async (id: string) => {
      const wasActive = activeIdsRef.current.has(id)
      activeIdsRef.current.delete(id)
      unsubscribeSession(id)
      try {
        await deleteLecture(id)
      } catch (err) {
        if (wasActive) {
          activeIdsRef.current.add(id)
          subscribeSession(id)
        }
        throw err
      }
      setLectures((current) => current.filter((item) => item.id !== id))
    },
    [subscribeSession, unsubscribeSession],
  )

  return {
    lectures,
    loading,
    error,
    wsError,
    wsStatus,
    wsReconnectAttempt,
    wsMaxReconnectAttempts: WS_MAX_RECONNECT_ATTEMPTS,
    isOnline,
    refresh,
    reconnectStreams,
    upload,
    retry,
    approve,
    replace,
    cancel,
    remove,
  }
}

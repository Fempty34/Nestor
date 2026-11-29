'use client'

import { useCallback, useEffect, useState } from 'react'
import Link from 'next/link'
import {
  ArrowLeft,
  BarChart3,
  Bird,
  KeyRound,
  Settings2,
  Terminal,
} from 'lucide-react'
import { AdminConfigView } from '@/components/admin/AdminConfigView'
import { AdminLogsView } from '@/components/admin/AdminLogsView'
import { AdminStatsView } from '@/components/admin/AdminStatsView'
import { Button, buttonVariants } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import {
  AdminApiError,
  getAdminConfig,
  getAdminStats,
  updateAdminConfig,
} from '@/lib/api-client'
import { cn } from '@/lib/utils'
import type {
  AdminConfigResponse,
  AdminStatsResponse,
  RuntimeConfigUpdate,
} from '@/types/admin'

type AdminTab = 'logs' | 'stats' | 'config'

const ADMIN_TABS: ReadonlyArray<{
  id: AdminTab
  label: string
  icon: typeof Terminal
}> = [
  { id: 'logs', label: 'Live Logs', icon: Terminal },
  { id: 'stats', label: 'Statistics', icon: BarChart3 },
  { id: 'config', label: 'Runtime Config', icon: Settings2 },
]

export default function AdminPage() {
  const [activeTab, setActiveTab] = useState<AdminTab>('logs')
  const [adminToken, setAdminToken] = useState<string>('')
  const [tokenInput, setTokenInput] = useState<string>('')
  const [authPromptVisible, setAuthPromptVisible] = useState<boolean>(false)

  const [stats, setStats] = useState<AdminStatsResponse | null>(null)
  const [statsLoading, setStatsLoading] = useState<boolean>(false)
  const [statsError, setStatsError] = useState<string | null>(null)

  const [configResponse, setConfigResponse] = useState<AdminConfigResponse | null>(null)
  const [configLoading, setConfigLoading] = useState<boolean>(false)
  const [configSaving, setConfigSaving] = useState<boolean>(false)
  const [configError, setConfigError] = useState<string | null>(null)

  useEffect(() => {
    const saved = window.localStorage.getItem('nestor_admin_token') ?? ''
    if (saved) {
      setAdminToken(saved)
      setTokenInput(saved)
    }
  }, [])

  const handleAuthError = useCallback(() => {
    setAuthPromptVisible(true)
  }, [])

  const loadStats = useCallback(async () => {
    setStatsLoading(true)
    setStatsError(null)
    try {
      const data = await getAdminStats(adminToken || undefined)
      setStats(data)
      setAuthPromptVisible(false)
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Unable to load statistics'
      setStatsError(msg)
      if (err instanceof AdminApiError && (err.status === 401 || err.status === 403)) {
        setAuthPromptVisible(true)
      }
    } finally {
      setStatsLoading(false)
    }
  }, [adminToken])

  const loadConfig = useCallback(async () => {
    setConfigLoading(true)
    setConfigError(null)
    try {
      const data = await getAdminConfig(adminToken || undefined)
      setConfigResponse(data)
      setAuthPromptVisible(false)
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Unable to load runtime config'
      setConfigError(msg)
      if (err instanceof AdminApiError && (err.status === 401 || err.status === 403)) {
        setAuthPromptVisible(true)
      }
    } finally {
      setConfigLoading(false)
    }
  }, [adminToken])

  useEffect(() => {
    if (activeTab === 'stats') {
      void loadStats()
    } else if (activeTab === 'config') {
      void loadConfig()
    }
  }, [activeTab, loadStats, loadConfig])

  const handleSaveConfig = useCallback(
    async (patch: RuntimeConfigUpdate) => {
      setConfigSaving(true)
      setConfigError(null)
      try {
        const updated = await updateAdminConfig(patch, adminToken || undefined)
        setConfigResponse(updated)
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Unable to save runtime config'
        setConfigError(msg)
        if (err instanceof AdminApiError && (err.status === 401 || err.status === 403)) {
          setAuthPromptVisible(true)
        }
        throw err
      } finally {
        setConfigSaving(false)
      }
    },
    [adminToken],
  )

  const handleApplyToken = (e: React.FormEvent) => {
    e.preventDefault()
    const cleaned = tokenInput.trim()
    if (cleaned) {
      window.localStorage.setItem('nestor_admin_token', cleaned)
    } else {
      window.localStorage.removeItem('nestor_admin_token')
    }
    setAdminToken(cleaned)
    setAuthPromptVisible(false)
  }

  return (
    <div className="min-h-dvh bg-[#09090b] text-foreground">
      <header className="border-b border-white/10">
        <div className="mx-auto flex h-16 max-w-5xl items-center justify-between gap-3 px-6">
          <div className="flex items-center gap-3">
            <Link
              href="/"
              className="flex items-center gap-3 transition-opacity hover:opacity-85"
            >
              <div className="flex size-8 items-center justify-center rounded-lg bg-gradient-to-br from-amber-400 via-orange-500 to-rose-600 text-white shadow-sm shadow-orange-950/40">
                <Bird className="size-4" strokeWidth={2.25} />
              </div>
              <span className="text-sm font-semibold tracking-tight">Nestor</span>
            </Link>
            <span className="text-white/20">/</span>
            <h1 className="text-sm font-medium text-zinc-200">Admin Console</h1>
          </div>

          <div className="flex items-center gap-2">
            <Button
              type="button"
              variant="ghost"
              size="xs"
              onClick={() => setAuthPromptVisible((prev) => !prev)}
              className="gap-1.5 text-xs text-muted-foreground"
            >
              <KeyRound className="size-3.5" />
              Token
            </Button>
            <Link
              href="/"
              className={cn(
                buttonVariants({ variant: 'outline', size: 'xs' }),
                'gap-1.5 text-xs',
              )}
            >
              <ArrowLeft className="size-3.5" />
              Dashboard
            </Link>
          </div>
        </div>
      </header>

      <main className="mx-auto flex max-w-5xl flex-col gap-6 px-6 py-8">
        {authPromptVisible && (
          <form
            onSubmit={handleApplyToken}
            className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-warning/30 bg-warning/10 p-3 text-xs"
          >
            <div className="flex items-center gap-2 text-amber-100">
              <KeyRound className="size-4 shrink-0 text-warning" />
              <span>
                Admin endpoints require an <code className="font-mono">X-Admin-Token</code>.
              </span>
            </div>
            <div className="flex items-center gap-2">
              <Input
                type="password"
                value={tokenInput}
                onChange={(e) => setTokenInput(e.target.value)}
                placeholder="Enter admin token…"
                aria-label="Admin token"
                className="h-8 w-56 bg-[#09090b] font-mono text-xs"
              />
              <Button type="submit" size="xs" className="h-8 text-xs">
                Apply
              </Button>
            </div>
          </form>
        )}

        {/* Tab Navigation */}
        <div
          role="tablist"
          aria-label="Admin sections"
          className="flex flex-wrap gap-2 border-b border-white/10 pb-3"
        >
          {ADMIN_TABS.map((tab) => {
            const Icon = tab.icon
            const isActive = activeTab === tab.id
            return (
              <button
                key={tab.id}
                role="tab"
                type="button"
                aria-selected={isActive}
                onClick={() => setActiveTab(tab.id)}
                className={cn(
                  'inline-flex items-center gap-2 rounded-lg border px-3.5 py-2 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring',
                  isActive
                    ? 'border-[#1e88e5] bg-[#1e88e5] text-white'
                    : 'border-white/10 bg-white/[0.03] text-zinc-400 hover:border-white/20 hover:bg-white/[0.07] hover:text-white',
                )}
              >
                <Icon className="size-3.5" />
                {tab.label}
              </button>
            )
          })}
        </div>

        {/* Active Tab Panel */}
        <div role="tabpanel">
          {activeTab === 'logs' && (
            <AdminLogsView
              adminToken={adminToken || undefined}
              onAuthError={handleAuthError}
            />
          )}
          {activeTab === 'stats' && (
            <AdminStatsView
              stats={stats}
              loading={statsLoading}
              error={statsError}
              onRefresh={() => void loadStats()}
            />
          )}
          {activeTab === 'config' && (
            <AdminConfigView
              configResponse={configResponse}
              loading={configLoading}
              saving={configSaving}
              error={configError}
              onSave={handleSaveConfig}
              onRefresh={() => void loadConfig()}
            />
          )}
        </div>
      </main>
    </div>
  )
}

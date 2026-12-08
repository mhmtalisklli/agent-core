import { useEffect, useState } from 'react'

export type RecordData = Record<string, unknown>
export type Params = Record<string, string | number | boolean | undefined | null>
export type Page<T = RecordData> = { items: T[]; total: number; page: number; size: number }
export type Remote<T> = { data?: T; error?: string; asOf?: number; loading: boolean; refreshing?: boolean; refresh: () => void }

export function endpoint(path: string, params: Params = {}) {
  const query = new URLSearchParams()
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== null && String(value).trim() !== '') query.set(key, String(value))
  }
  return `/api/control${path}${query.size ? `?${query}` : ''}`
}

export async function fetchData<T>(url: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers)
  headers.set('X-AgentCore-Client', 'dashboard')
  const response = await fetch(url, { ...init, headers, credentials: 'same-origin', cache: 'no-store' })
  if (!response.ok) {
    const message: Record<number, string> = {
      401: 'Yetkili işletici anahtarını kontrol edin.', 403: 'Bu istek için erişim yetkisi bulunamadı.',
      404: 'İstenen kayıt veya işlem bulunamadı.', 409: 'İşlem mevcut durumda uygulanamıyor.',
      422: 'Girilen filtreleri veya alanları kontrol edin.', 503: 'Yerel veri kaynağına şu anda ulaşılamıyor.',
    }
    throw new Error(message[response.status] ?? `Sunucu yanıtı ${response.status}`)
  }
  return await response.json() as T
}

export function useRemote<T>(url: string | undefined, interval = 12_000): Remote<T> {
  const [version, setVersion] = useState(0)
  const [state, setState] = useState<{ url: string; data?: T; error?: string; asOf?: number }>()
  useEffect(() => {
    if (!url) return
    let closed = false
    let busy = false
    let timer: ReturnType<typeof setTimeout> | undefined
    const controller = new AbortController()
    async function load() {
      if (closed || busy || document.hidden) return
      busy = true
      if (timer) clearTimeout(timer)
      try {
        const data = await fetchData<T>(url!, { signal: controller.signal })
        if (!closed) setState({ url: url!, data, asOf: Date.now() })
      } catch (error) {
        if (!closed) setState(prev => ({
          ...(prev?.url === url ? prev : {}), url: url!,
          error: error instanceof TypeError ? 'Yerel sunucuya bağlanılamadı.' : String((error as Error).message),
        }))
      } finally {
        busy = false
        if (!closed && interval) timer = setTimeout(load, interval)
      }
    }
    const visible = () => { if (!document.hidden) void load() }
    void load()
    document.addEventListener('visibilitychange', visible)
    return () => {
      closed = true
      controller.abort()
      if (timer) clearTimeout(timer)
      document.removeEventListener('visibilitychange', visible)
    }
  }, [url, interval, version])
  const current = state?.url === url ? state : undefined
  const previous = url && state?.url.split('?')[0] === url.split('?')[0] ? state : undefined
  return { ...(current ?? previous), loading: Boolean(url) && !current && !previous,
    refreshing: !current && previous?.data !== undefined, refresh: () => setVersion(value => value + 1) }
}

export function object(value: unknown): RecordData {
  return value && typeof value === 'object' && !Array.isArray(value) ? value as RecordData : {}
}

export function rows(value: unknown): RecordData[] {
  return Array.isArray(value) ? value.map(object) : []
}

export function strings(value: unknown): string[] {
  return Array.isArray(value) ? value.filter((item): item is string => typeof item === 'string') : []
}

export function string(value: unknown, fallback = '—'): string {
  return typeof value === 'string' && value.length ? value : fallback
}

export function numeric(value: unknown): number | undefined {
  if (typeof value === 'number' && Number.isFinite(value)) return value
  if (typeof value === 'string' && value.trim() && Number.isFinite(Number(value))) return Number(value)
  return undefined
}

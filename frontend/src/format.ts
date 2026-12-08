import { numeric, string } from './api'

export const zone = 'Europe/Istanbul'
const dateFormat = new Intl.DateTimeFormat('tr-TR', { timeZone: zone, day: '2-digit', month: 'short', year: 'numeric' })
const clockFormat = new Intl.DateTimeFormat('tr-TR', { timeZone: zone, hour: '2-digit', minute: '2-digit' })
const preciseClockFormat = new Intl.DateTimeFormat('tr-TR', { timeZone: zone, hour: '2-digit', minute: '2-digit', second: '2-digit' })
const ymdFormat = new Intl.DateTimeFormat('en-CA', { timeZone: zone, year: 'numeric', month: '2-digit', day: '2-digit' })

export function dateTime(value: unknown, part: 'date' | 'time' | 'both' | 'precise' = 'both'): string {
  const stamp = typeof value === 'string' || typeof value === 'number' ? new Date(value) : undefined
  if (!stamp || Number.isNaN(stamp.valueOf())) return '—'
  if (part === 'time') return clockFormat.format(stamp)
  if (part === 'date') return dateFormat.format(stamp)
  return `${dateFormat.format(stamp)} · ${(part === 'precise' ? preciseClockFormat : clockFormat).format(stamp)}`
}

export function localDay(offset = 0, anchor = Date.now()): string {
  return ymdFormat.format(new Date(anchor - offset * 86_400_000))
}

export function num(value: unknown, digits = 0): string {
  const number = numeric(value)
  return number === undefined ? '—' : new Intl.NumberFormat('tr-TR', { maximumFractionDigits: digits }).format(number)
}

export function percent(value: unknown, fraction = false): string {
  const number = numeric(value)
  return number === undefined ? '—' : `%${num(number * (fraction ? 100 : 1), 1)}`
}

export function usd(value: unknown): string {
  const number = numeric(value)
  return number === undefined ? 'Bilinmiyor' : `$${num(number, 6)}`
}

export function duration(value: unknown): string {
  const seconds = numeric(value)
  if (seconds === undefined) return '—'
  if (seconds >= 86_400) return `${Math.floor(seconds / 86_400)} g ${Math.floor(seconds / 3600) % 24} sa`
  if (seconds >= 3600) return `${Math.floor(seconds / 3600)} sa ${Math.floor(seconds / 60) % 60} dk`
  if (seconds >= 60) return `${Math.floor(seconds / 60)} dk ${seconds % 60} sn`
  return `${num(seconds)} sn`
}

export function bytes(value: unknown): string {
  const bytes = numeric(value)
  return bytes === undefined ? '—' : `${num(bytes / 1024 ** 3, 1)} GiB`
}

export function short(value: unknown, length = 12): string {
  const text = string(value)
  return text.length > length ? `${text.slice(0, length)}…` : text
}

export function scoreline(value: unknown): string {
  if (Array.isArray(value) && value.length === 2) return `${num(value[0])}–${num(value[1])}`
  if (value && typeof value === 'object' && 'home' in value && 'away' in value) return `${num(value.home)}–${num(value.away)}`
  return '—'
}

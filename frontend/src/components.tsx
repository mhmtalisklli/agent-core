import { ChevronDown, ChevronLeft, ChevronRight, ChevronsUpDown, CircleAlert, Database, Radio, RotateCw, X } from 'lucide-react'
import { useEffect, useId, useRef, useState, type ReactNode } from 'react'
import { numeric, object, type Page, type Params, type RecordData, type Remote } from './api'
import { dateTime, num } from './format'
import { label } from './labels'

const positive = new Set(['healthy', 'active', 'succeeded', 'settled', 'approved', 'validated', 'observed', 'completed', 'registered', 'complete'])
const negative = new Set(['failed', 'unavailable', 'rejected', 'quarantined', 'invalid_output', 'error'])
const caution = new Set(['stale', 'pending', 'waiting_for_approval', 'warning', 'retry', 'timeout', 'partial', 'leased', 'screened_only'])
const interactive = new Set(['running', 'research', 'primary_research', 'shadow', 'scheduled', 'queued', 'new'])

export function Badge({ value, children }: { value: unknown; children?: ReactNode }) {
  const id = typeof value === 'string' ? value : 'unknown'
  const tone = positive.has(id) ? 'green' : negative.has(id) ? 'red' : caution.has(id) ? 'amber' : interactive.has(id) ? 'blue' : 'muted'
  return <span className={`badge ${tone}`}><i />{children ?? label(id)}</span>
}

export function Panel({ title, subtitle, extra, children, className = '' }: {
  title?: ReactNode; subtitle?: ReactNode; extra?: ReactNode; children: ReactNode; className?: string
}) {
  return <section className={`panel ${className}`}>
    {title && <header className="panel-head"><div><h2>{title}</h2>{subtitle && <p>{subtitle}</p>}</div>{extra}</header>}
    {children}
  </section>
}

export function PageTitle({ title, detail, actions }: { title: string; detail?: string; actions?: ReactNode }) {
  return <header className="page-title"><div><h1>{title}</h1>{detail && <p>{detail}</p>}</div>{actions}</header>
}

export function Stat({ name, value, detail, icon, color = 'blue' }: {
  name: string; value: ReactNode; detail?: ReactNode; icon: ReactNode; color?: 'blue' | 'violet' | 'green' | 'amber'
}) {
  return <article className="panel stat">
    <div className="stat-top"><span>{name}</span><span className={`icon-box ${color}`}>{icon}</span></div>
    <strong>{value}</strong>{detail && <div className="stat-detail">{detail}</div>}
  </article>
}

export function Empty({ text = 'Bu seçim için kayıt bulunamadı.' }: { text?: string }) {
  return <div className="empty"><Database size={23} strokeWidth={1.55} /><p>{text}</p></div>
}

export function Loading() {
  return <div className="loading" role="status"><span className="spinner" /> Kayıtlar yükleniyor…</div>
}

export function Issue({ message, retry, stale = false }: { message: string; retry: () => void; stale?: boolean }) {
  return <div className="issue" role="alert"><CircleAlert size={18} /><span>{message} {stale && 'Son alınan ölçüm gösteriliyor.'}</span>
    <button className="btn compact" onClick={retry}><RotateCw size={14} /> Yenile</button>
  </div>
}

export function RemoteContent<T>({ remote, children }: { remote: Remote<T>; children: (data: T) => ReactNode }) {
  if (remote.loading) return <Loading />
  return <div aria-busy={remote.refreshing || undefined} className="remote-data">
    {remote.error && <Issue message={remote.error} retry={remote.refresh} stale={remote.data !== undefined} />}
    {remote.data === undefined ? null : children(remote.data)}</div>
}

export function Live({ asOf, stale = false, refresh }: { asOf?: number; stale?: boolean; refresh: () => void }) {
  return <div className="live-wrap"><span className={`live-label ${stale ? 'stale' : ''}`}>
    <Radio size={14} />{asOf ? `${stale ? 'Önceki ölçüm' : 'Canlı'} · ${dateTime(asOf, 'time')}` : 'Bağlanıyor'}
  </span><button className="icon-btn" title="Yenile" aria-label="Yenile" onClick={refresh}><RotateCw size={16} /></button></div>
}

export function useFilters(storage: string, defaults: Params = {}) {
  const load = (): Params => {
    try { return { ...defaults, ...JSON.parse(sessionStorage.getItem(`agentcore:${storage}`) || '{}') } as Params }
    catch { return defaults }
  }
  const [state, update] = useState(() => ({ storage, values: load() }))
  const values = state.storage === storage ? state.values : load()
  useEffect(() => {
    sessionStorage.setItem(`agentcore:${storage}`, JSON.stringify(values))
  }, [storage, values])
  const setValues = (change: (previous: Params) => Params) =>
    update(current => ({ storage, values: change(current.storage === storage ? current.values : load()) }))
  function set(key: string, value: Params[string]) {
    setValues(current => ({ ...current, [key]: value, ...(key === 'page' ? {} : { page: 1 }) }))
  }
  function sort(key: string) {
    setValues(current => ({ ...current, sort: key, direction: current.sort === key && current.direction === 'asc' ? 'desc' : 'asc', page: 1 }))
  }
  return { values, set, sort, reset: () => setValues(() => defaults) }
}

export function Search({ value, onChange, placeholder = 'Ara…' }: { value?: unknown; onChange: (value: string) => void; placeholder?: string }) {
  const [text, setText] = useState(String(value ?? ''))
  const callback = useRef(onChange)
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  useEffect(() => { callback.current = onChange }, [onChange])
  useEffect(() => { setText(String(value ?? '')) }, [value])
  useEffect(() => () => clearTimeout(timer.current), [])
  return <input type="search" className="filter search" aria-label={placeholder} placeholder={placeholder} value={text} onChange={event => {
    const input = event.currentTarget.value
    setText(input)
    clearTimeout(timer.current)
    timer.current = setTimeout(() => callback.current(input), 260)
  }} />
}

export function Select({ title, value, options, onChange, all }: {
  title: string; value?: unknown; options: [string, string][]; onChange: (value: string) => void; all?: string
}) {
  return <label className="field"><span>{title}</span><span className="select-wrap">
    <select aria-label={title} className="filter" value={String(value ?? '')} onChange={event => onChange(event.target.value)}>
      {all !== undefined && <option value="">{all}</option>}
      {options.map(([value, name]) => <option key={value} value={value}>{name}</option>)}
    </select><ChevronDown size={14} />
  </span></label>
}

export function DateFields({ values, set }: { values: Params; set: (key: string, value: string) => void }) {
  return <>{[['start', 'Başlangıç'], ['end', 'Bitiş']].map(([key, name]) => <label className="field" key={key}>
    <span>{name}</span><input type="date" className="filter" value={String(values[key] ?? '')}
      min={key === 'end' ? String(values.start ?? '') : undefined}
      max={key === 'start' ? String(values.end ?? '') : undefined} onChange={event => set(key, event.target.value)} />
  </label>)}</>
}

export function Tabs({ active, change, items, name }: { active: string; change: (key: string) => void; items: [string, string][]; name: string }) {
  return <div className="tabs" role="tablist" aria-label={name}>{items.map(([key, title]) =>
    <button type="button" role="tab" key={key} aria-selected={active === key} onClick={() => change(key)}>{title}</button>)}</div>
}

export type Column<T> = { key: string; title: ReactNode; cell: (item: T) => ReactNode; sortable?: boolean; numeric?: boolean }
export function Table<T>({ rows, columns, rowKey, onSort, sort, direction, empty }: {
  rows: readonly T[]; columns: Column<T>[]; rowKey: (item: T, index: number) => string; onSort?: (key: string) => void;
  sort?: string; direction?: string; empty?: string
}) {
  if (!rows.length) return <Empty text={empty} />
  return <div className="table-scroll"><table><thead><tr>{columns.map(column => <th key={column.key} scope="col"
    className={column.numeric ? 'numeric' : ''} aria-sort={column.key === sort ? direction === 'asc' ? 'ascending' : 'descending' : undefined}>
    {column.sortable && onSort ? <button className="sort" onClick={() => onSort(column.key)}>{column.title}
      {column.key === sort ? <ChevronDown size={14} className={direction === 'asc' ? 'ascending' : ''} /> : <ChevronsUpDown size={13} />}</button> : column.title}
  </th>)}</tr></thead><tbody>{rows.map((item, index) => <tr key={rowKey(item, index)}>{columns.map(column =>
    <td className={column.numeric ? 'numeric' : ''} key={column.key}>{column.cell(item)}</td>)}</tr>)}</tbody></table></div>
}

export function Pagination({ page, change }: { page: Page<unknown>; change: (page: number) => void }) {
  const pages = Math.max(1, Math.ceil(page.total / page.size))
  const first = page.total ? Math.min((page.page - 1) * page.size + 1, page.total) : 0
  return <footer className="pagination"><span>{num(first)}–{num(Math.min(page.page * page.size, page.total))} / {num(page.total)} kayıt</span>
    <div><button className="icon-btn" title="Önceki sayfa" aria-label="Önceki sayfa" disabled={page.page <= 1} onClick={() => change(page.page - 1)}><ChevronLeft size={17} /></button>
      <span>{page.page} / {pages}</span><button className="icon-btn" title="Sonraki sayfa" aria-label="Sonraki sayfa" disabled={page.page >= pages} onClick={() => change(page.page + 1)}><ChevronRight size={17} /></button></div>
  </footer>
}

export function LinkRow({ children, href, onClick }: { children: ReactNode; href?: string; onClick?: () => void }) {
  return href ? <a className="row-link" href={href}>{children}</a> : <button className="row-link" onClick={onClick}>{children}</button>
}

export function Drawer({ title, overline, close, children }: { title: string; overline?: string; close: () => void; children: ReactNode }) {
  const ref = useRef<HTMLDialogElement>(null)
  const id = useId()
  useEffect(() => {
    const node = ref.current!
    node.showModal()
    const old = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    return () => { node.close(); document.body.style.overflow = old }
  }, [])
  return <dialog className="drawer" ref={ref} aria-labelledby={id} onCancel={event => { event.preventDefault(); close() }}>
    <header className="drawer-head"><div>{overline && <div className="eyebrow">{overline}</div>}<h2 id={id}>{title}</h2></div>
      <button className="icon-btn" aria-label="Ayrıntıyı kapat" onClick={close}><X size={20} /></button>
    </header><div className="drawer-body">{children}</div>
  </dialog>
}

export function Facts({ items }: { items: [string, ReactNode][] }) {
  return <dl className="facts">{items.map(([term, value]) => <div key={term}><dt>{term}</dt><dd>{value ?? '—'}</dd></div>)}</dl>
}

export function Structured({ value }: { value: unknown }) {
  if (value === null || value === undefined) return <span className="muted-text">—</span>
  if (typeof value === 'number') return <>{num(value, 5)}</>
  if (typeof value === 'boolean') return <>{value ? 'Evet' : 'Hayır'}</>
  if (typeof value === 'string') return <span className="actual-value">{value}</span>
  if (Array.isArray(value) && value.every(x => x === null || typeof x !== 'object')) {
    return value.length ? <span className="actual-value">{value.map(item => typeof item === 'number' ? num(item, 5) : String(item ?? '—')).join(' · ')}</span> : <span className="muted-text">—</span>
  }
  const items = Array.isArray(value) ? value.map((item, index) => [String(index + 1), item] as const) : Object.entries(object(value))
  return items.length ? <dl className="structured">{items.map(([key, nested]) => <div key={key}>
    {nested && typeof nested === 'object' && (!Array.isArray(nested) || nested.some(item => typeof item === 'object' && item))
      ? <details><summary>{label(key)}</summary><Structured value={nested} /></details>
      : <><dt>{label(key)}</dt><dd><Structured value={nested} /></dd></>}
  </div>)}</dl> : <span className="muted-text">—</span>
}

export function recordPage(value: RecordData): Page<RecordData> {
  return { items: Array.isArray(value.items) ? value.items.map(object) : [], total: numeric(value.total) ?? 0,
    page: numeric(value.page) ?? 1, size: numeric(value.size) ?? 25 }
}

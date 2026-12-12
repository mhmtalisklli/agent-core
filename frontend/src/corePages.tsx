import { Activity as Pulse, ArrowUpRight, Bot, CalendarClock, CircleDollarSign, Clock3, Cpu, DatabaseZap,
  HardDrive, Layers3, ListTodo, MemoryStick, Network, ShieldCheck, Timer, TriangleAlert } from 'lucide-react'
import { useEffect, useState, type FormEvent } from 'react'
import { endpoint, fetchData, numeric, object, rows, string, strings, type Page, type RecordData, useRemote } from './api'
import { BarChart, type Point } from './charts'
import { Badge, DateFields, Drawer, Empty, Facts, LinkRow, Live, PageTitle, Pagination, Panel, RemoteContent,
  Search, Select, Stat, Structured, Table, Tabs, useFilters, type Column } from './components'
import { bytes, dateTime, duration, localDay, num, percent, short, usd } from './format'
import { label } from './labels'

const football = '/football'
const badge = (value: unknown) => <Badge value={value} />
const rowId = (row: RecordData, i: number) => string(row.id ?? row.key, String(i))
const options = (values: string[]): [string, string][] => values.map(value => [value, label(value)])
const smallDate = (value: unknown) => <time className="quiet">{dateTime(value)}</time>
const href = (page: string, detail: unknown) => `#${page}?detail=${encodeURIComponent(string(detail, ''))}`
const taskStates = ['running', 'queued', 'waiting_for_approval', 'succeeded', 'failed', 'cancelled', 'rejected']

export type PageProps = { detail?: string; close: () => void }

function overviewTrend(value: unknown, at: string): Point[] {
  const counts = new Map<string, { value: number; extra: number }>()
  for (const row of rows(value)) {
    const key = new Date(string(row.hour)).toISOString().slice(0, 13)
    const entry = counts.get(key) ?? { value: 0, extra: 0 }
    if (row.status === 'succeeded') entry.value += numeric(row.count) ?? 0
    if (row.status === 'failed') entry.extra += numeric(row.count) ?? 0
    counts.set(key, entry)
  }
  const date = new Date(at).valueOf()
  if (!Number.isFinite(date)) return []
  return Array.from({ length: 24 }, (_, index) => {
    const stamp = date - (23 - index) * 3600_000
    return { label: dateTime(stamp, 'time').slice(0, 2) + ':00',
      ...(counts.get(new Date(stamp).toISOString().slice(0, 13)) ?? { value: 0, extra: 0 }) }
  })
}

function HealthRows({ system }: { system: RecordData }) {
  return <div className="health-list">{rows(system.services).map(service => <div key={string(service.id)} className="health-row">
    <div><span className="health-icon"><Network size={16} /></span><div><strong>{label(service.id)}</strong>
      <small>{service.last_success ? `Son temas ${dateTime(service.last_success, 'time')}` : 'Son temas kaydı yok'}</small></div></div>
    <Badge value={service.state} />
  </div>)}</div>
}

function ActivityList({ value }: { value: unknown }) {
  const events = rows(value)
  if (!events.length) return <Empty />
  return <div className="timeline">{events.map((row, index) => <article key={rowId(row, index)}>
    <span className={`timeline-dot ${string(row.severity, 'info')}`} />
    <div><strong>{label(row.event)}</strong><p>{row.task && row.workflow ? <a href={href('tasks', row.task)}>{label(row.workflow)}</a> : label(row.source)}</p></div>
    <span className="quiet">{dateTime(row.at, 'time')}</span>
  </article>)}</div>
}

export function Overview() {
  const remote = useRemote<RecordData>(endpoint('/overview'), 10_000)
  return <>
    <PageTitle title="Genel Bakış" detail="AgentCore çalışma durumu ve futbol araştırmasının son ölçümleri" actions={<Live asOf={remote.asOf} stale={Boolean(remote.error)} refresh={remote.refresh} />} />
    <RemoteContent remote={remote}>{data => {
      const sports = object(data.football), system = object(data.system), states = object(data.agent_states)
      const tasks = object(data.tasks), counts = object(tasks.counts), targets = object(sports.targets)
      const model = rows(sports.models).find(item => item.state === 'primary_research')
      const registry = object(sports.registry), usage = rows(data.api_usage)
      const providers = usage.filter(row => !['ollama', 'mock'].includes(string(row.provider)))
      const costs = providers.map(row => numeric(row.cost_usd)).filter((value): value is number => value !== undefined)
      const missing = providers.reduce((sum, row) => sum + (numeric(row.unknown_cost) ?? 0), 0)
      return <div className="dashboard-stack">
        <div className="stat-grid">
          <Stat name="Agent'lar" value={num(data.agents)} icon={<Bot size={20} />} detail={<><b>{num(states.active)}</b> etkin · {num(states.idle)} boşta · {num(states.unavailable)} kullanılamıyor</>} />
          <Stat name="Açık görevler" value={num((numeric(counts.queued) ?? 0) + (numeric(counts.running) ?? 0) + (numeric(counts.waiting_for_approval) ?? 0))} icon={<ListTodo size={20} />} color="violet" detail={<>{num(counts.running ?? 0)} çalışıyor · {num(counts.queued ?? 0)} sırada</>} />
          <Stat name="Futbol maç kayıtları" value={num(sports.fixtures)} icon={<DatabaseZap size={20} />} color="green" detail={`${num(sports.organizations)} organizasyon`} />
          <Stat name="Kayıtlı faktör grubu" value={num(registry.total)} icon={<Layers3 size={20} />} color="amber"
            detail={`${num(object(targets.home_goals).numeric_columns)} sayısal gol girdisi · ${num(registry.autonomous)} otonom`} />
        </div>
        <div className="overview-grid">
          <Panel title="Görev etkinliği" subtitle="Son 24 saatte tamamlanan iş akışları" extra={<a className="subtle-link" href="#tasks">Görevler <ArrowUpRight size={15} /></a>}>
            <div className="chart-pad"><div className="legend"><span><i className="swatch primary" /> Başarılı</span><span><i className="swatch secondary" /> Başarısız</span></div>
              <BarChart points={overviewTrend(tasks.trend, string(data.at, ''))} name="Son 24 saat görev sonuçları" stacked />
              <div className="chart-foot"><span>Toplam <b>{num(counts.succeeded ?? 0)}</b> başarılı görev</span><span><b>{num(counts.failed ?? 0)}</b> başarısız görev</span></div>
            </div>
          </Panel>
          <Panel title="Servis sağlığı" subtitle={`AgentCore çalışma süresi ${duration(system.uptime_seconds)}`} extra={<a className="subtle-link" href="#system">Sistem <ArrowUpRight size={15} /></a>}>
            <HealthRows system={system} />
          </Panel>
        </div>
        <div className="overview-third">
          <Panel title="Son aktiviteler" extra={<a className="subtle-link" href="#activity">Tümü <ArrowUpRight size={15} /></a>}><ActivityList value={rows(data.activity).slice(0, 5)} /></Panel>
          <Panel title="Yaklaşan zamanlar" extra={<a className="subtle-link" href="#tasks?view=plans">Planlar <ArrowUpRight size={15} /></a>}>
            {rows(data.schedules).length ? <div className="mini-list">{rows(data.schedules).slice(0, 5).map(row => <article key={string(row.id)}>
              <span className="small-icon"><CalendarClock size={17} /></span><div><LinkRow href={href('tasks', `schedule:${string(row.id)}`)}>{label(row.id)}</LinkRow><small>{dateTime(row.next_at)}</small></div>
              <span className="quiet">{num(row.priority)}</span></article>)}</div> : <Empty text="Etkin plan bulunamadı." />}
          </Panel>
          <Panel title="Araştırma ve API" extra={<a className="subtle-link" href="#models">Modeller <ArrowUpRight size={15} /></a>}>
            <div className="insight-list"><div><Layers3 size={17} /><span><small>Birincil araştırma modeli</small><LinkRow href={model ? href('models', model.key) : '#models'}>{string(model?.version)}</LinkRow></span></div>
              <div><Pulse size={17} /><span><small>Son keşif çalışmasında yeni kayıt</small><b>{num(rows(sports.recent_discoveries)[0]?.registered)}</b></span></div>
              <div><CircleDollarSign size={17} /><span><small>Bugün ölçülen dış API maliyeti</small><b>{costs.length ? usd(costs.reduce((a, b) => a + b, 0)) : 'Bilinmiyor'}</b>
                  <small>{providers.reduce((sum, row) => sum + (numeric(row.calls) ?? 0), 0)} istek kaydı{missing ? ` · ${missing} maliyet belirsiz` : ''}</small></span></div></div>
          </Panel>
        </div>
        {rows(data.active_tasks).length > 0 && <Panel title="Şu anda çalışan görevler"><Table rows={rows(data.active_tasks)} columns={taskColumns} rowKey={rowId} /></Panel>}
      </div>
    }}</RemoteContent>
  </>
}

export function SystemPage() {
  const remote = useRemote<RecordData>(endpoint('/system'), 7_000)
  const [points, setPoints] = useState<Point[]>([])
  const sample = remote.data?.sampled_at
  useEffect(() => {
    if (!sample || !remote.data) return
    const cpu = rows(remote.data.resources).find(item => item.id === 'cpu')
    if (numeric(cpu?.percent) === undefined) return
    setPoints(old => [...old, { label: dateTime(sample, 'time'), value: numeric(cpu?.percent)! }].slice(-15))
  }, [sample, remote.data])
  return <><PageTitle title="Sistem" detail="Yerel donanım ölçümleri ve servis bağlantıları" actions={<Live asOf={remote.asOf} stale={Boolean(remote.error)} refresh={remote.refresh} />} />
    <RemoteContent remote={remote}>{data => <div className="dashboard-stack"><div className="stat-grid">
      {rows(data.resources).map(row => {
        const name = row.id === 'memory' ? 'Bellek' : row.id === 'cpu' ? 'İşlemci' : 'Disk'
        const Icon = row.id === 'memory' ? MemoryStick : row.id === 'cpu' ? Cpu : HardDrive
        return <Stat key={string(row.id)} name={name} value={percent(row.percent)} icon={<Icon size={20} />} detail={row.total_bytes ? `${bytes(row.used_bytes)} / ${bytes(row.total_bytes)}` : 'Sistem genelinde ölçüm'} />
      })}
      <Stat name="Çalışma süresi" value={duration(data.uptime_seconds)} icon={<Clock3 size={20} />} color="green" detail={`Başlatıldı · ${dateTime(data.started_at)}`} />
    </div><div className="overview-grid">
      <Panel title="İşlemci ölçümleri" subtitle="Bu oturumda alınan son 15 örnek"><div className="chart-pad"><BarChart points={points} name="İşlemci kullanım yüzdesi" unit="%" /></div></Panel>
      <Panel title="Bağlantılar"><HealthRows system={data} /></Panel>
    </div><Panel title="Çalışma ortamı"><Facts items={[
      ['PostgreSQL şeması', string(data.schema_revision)], ['Zamanlayıcı turu', data.scheduler_tick_ms === null ? '—' : `${num(data.scheduler_tick_ms, 2)} ms`],
      ['Ana makinenin çalışma süresi', duration(data.host_uptime_seconds)], ['Ölçüm zamanı', dateTime(data.sampled_at)],
      ['AgentCore süreç belleği', bytes(data.process_rss_bytes)],
    ]} /></Panel></div>}</RemoteContent></>
}

export function AgentsPage({ detail, close }: PageProps) {
  const filters = useFilters('agents')
  const remote = useRemote<Page>(endpoint('/agents', filters.values))
  const view = useRemote<RecordData>(detail ? endpoint(`/agents/${encodeURIComponent(detail)}`) : undefined)
  const columns: Column<RecordData>[] = [
    { key: 'id', title: 'Agent', sortable: true, cell: row => <><LinkRow href={href('agents', row.id)}>{label(row.id)}</LinkRow><small className="cell-sub">{row.version as string}</small></> },
    { key: 'state', title: 'Durum', sortable: true, cell: row => badge(row.state) },
    { key: 'workflow', title: 'Çalıştığı görev', cell: row => row.run_id ? <LinkRow href={href('tasks', row.run_id)}>{label(row.workflow)}</LinkRow> : '—' },
    { key: 'last_activity', title: 'Son hareket', cell: row => smallDate(row.last_activity) },
    { key: 'next_at', title: 'Sonraki plan', cell: row => smallDate(row.next_at) },
    { key: 'calls', title: 'Yürütme', sortable: true, numeric: true, cell: row => num(row.calls) },
    { key: 'failed', title: 'Hata', sortable: true, numeric: true, cell: row => num(row.failed) },
  ]
  return <><PageTitle title="Agent'lar" detail="Kayıtlı roller, yürütme geçmişi ve etkin görevler" actions={<Live asOf={remote.asOf} stale={Boolean(remote.error)} refresh={remote.refresh} />} />
    <Panel><div className="filters"><Search placeholder="Agent veya yetki ara" value={filters.values.q} onChange={value => filters.set('q', value)} />
      <Select title="Durum" all="Tümü" value={filters.values.state} options={options(['active', 'idle', 'unavailable'])} onChange={value => filters.set('state', value)} />
    </div><RemoteContent remote={remote}>{data => <><Table rows={data.items} columns={columns} rowKey={rowId} onSort={filters.sort} sort={String(filters.values.sort)} direction={String(filters.values.direction)} />
      <Pagination page={data} change={value => filters.set('page', value)} /></>}</RemoteContent></Panel>
    {detail && <Drawer title={label(detail)} overline="Agent ayrıntısı" close={close}><RemoteContent remote={view}>{data => {
      const entry = object(data.agent)
      return <><Facts items={[
        ['Kimlik', string(entry.id)], ['Durum', badge(entry.state)], ['Sorumluluklar', strings(entry.permissions).join(' · ') || '—'],
        ['Uygulama', string(entry.implementation)], ['Başlangıç', dateTime(entry.started_at)], ['Geçen süre', duration(entry.elapsed_seconds)],
        ['Son kalp atımı', dateTime(entry.last_heartbeat)], ['Son doğrulanmış işlem', dateTime(entry.last_success)],
        ['Sonraki zaman', dateTime(entry.next_at)], ['Model', entry.model ? `${label(entry.provider)} · ${string(entry.model)}` : '—'],
        ['Model gözlem zamanı', dateTime(entry.model_observed_at)], ['Geçmiş', `${num(entry.successful)} başarılı · ${num(entry.failed)} başarısız`],
      ]} /><Panel title="Son denemeler"><Structured value={data.recent} /></Panel><Panel title="Son hatalar"><Structured value={data.errors} /></Panel></>
    }}</RemoteContent></Drawer>}
  </>
}

const taskColumns: Column<RecordData>[] = [
  { key: 'workflow', title: 'İş akışı', sortable: true, cell: row => <><LinkRow href={href('tasks', row.id)}>{label(row.workflow)}</LinkRow><small className="cell-sub mono">{short(row.id)}</small></> },
  { key: 'status', title: 'Durum', sortable: true, cell: row => badge(row.status) },
  { key: 'created_at', title: 'Oluşturuldu', sortable: true, cell: row => smallDate(row.created_at) },
  { key: 'elapsed_seconds', title: 'Süre', cell: row => duration(row.elapsed_seconds) },
  { key: 'priority', title: 'Öncelik', numeric: true, cell: row => num(row.priority) },
  { key: 'attempt_count', title: 'Deneme', numeric: true, cell: row => num(row.attempt_count) },
]

const occurrenceColumns: Column<RecordData>[] = [
  { key: 'schedule', title: 'Plan', sortable: true, cell: row => <LinkRow href={href('tasks', `schedule:${string(row.schedule)}`)}>{label(row.schedule)}</LinkRow> },
  { key: 'state', title: 'Durum', sortable: true, cell: row => badge(row.state) },
  { key: 'at', title: 'Zamanı', sortable: true, cell: row => smallDate(row.at) },
  { key: 'ready_at', title: 'Sıradaki deneme', cell: row => row.state === 'retry' ? smallDate(row.ready_at) : '—' },
  { key: 'attempt', title: 'Deneme', sortable: true, numeric: true, cell: row => num(row.attempt) },
  { key: 'run', title: 'Çalıştırma', cell: row => row.run_id ? <LinkRow href={href('tasks', row.run_id)}>{short(row.run_id)}</LinkRow> : '—' },
]

const actionName: Record<string, string> = { cancel: 'Görevi iptal et', retry: 'Zamanlanmış görevi yeniden dene', pause: 'Planı duraklat', resume: 'Planı sürdür', stop_premium: 'Ücretli işlemleri acil durdur' }

function ActionForm({ choices, target, done }: { choices: string[]; target: string; done: () => void }) {
  const [action, setAction] = useState('')
  const [confirmed, setConfirmed] = useState(false)
  const [pending, setPending] = useState(false)
  const [message, setMessage] = useState('')
  const [failed, setFailed] = useState(false)
  async function perform(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const form = event.currentTarget
    const key = String(new FormData(form).get('credential') ?? '')
    if (!confirmed || !action || !key || pending) return
    form.reset()
    setPending(true)
    setMessage('')
    try {
      await fetchData(endpoint('/actions'), { method: 'POST', headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${key}` },
        body: JSON.stringify({ operation: action, target, confirm: true, request_id: crypto.randomUUID() }) })
      setFailed(false)
      setMessage('İşlem kaydedildi.')
      setAction('')
      done()
    } catch (error) {
      setFailed(true)
      setMessage((error as Error).message)
    } finally {
      setPending(false)
      setConfirmed(false)
    }
  }
  return <>{choices.length > 0 && <div className="action-group">{choices.map(item => <button key={item} className={(item === 'cancel' || item === 'stop_premium') ? 'btn danger' : 'btn'} onClick={() => { setAction(item); setConfirmed(false) }}>{actionName[item]}</button>)}</div>}
    {action && <form className="confirm" onSubmit={perform} aria-label={actionName[action]}>
      <strong>{actionName[action]}</strong>
      <label className="field"><span>Yerel işletici anahtarı</span><input type="password" name="credential" autoComplete="off" required className="filter" /></label>
      <label className="check"><input type="checkbox" checked={confirmed} onChange={event => setConfirmed(event.target.checked)} /> Bu işlemi onaylıyorum</label>
      <div className="action-group"><button className="btn primary" disabled={!confirmed || pending}>{pending ? 'İşleniyor…' : 'Uygula'}</button>
        <button type="button" className="btn" onClick={() => setAction('')}>Vazgeç</button></div>
    </form>}
    {message && <p className={failed ? 'error-text' : 'success-text'} role={failed ? 'alert' : 'status'}>{message}</p>}
  </>
}

export function TasksPage({ detail, close, initialView }: PageProps & { initialView?: string }) {
  const [view, setView] = useState(initialView && ['tasks', 'plans', 'history'].includes(initialView) ? initialView : 'tasks')
  const filters = useFilters(`tasks:${view}`)
  const tasks = useRemote<Page>(view === 'tasks' ? endpoint('/tasks', filters.values) : undefined)
  const plans = useRemote<RecordData[]>(endpoint('/schedules'), 15_000)
  const history = useRemote<Page>(view === 'history' ? endpoint('/occurrences', filters.values) : undefined)
  const scheduleKey = detail?.startsWith('schedule:') ? detail.slice(9) : undefined
  const run = useRemote<RecordData>(detail && !scheduleKey ? endpoint(`/tasks/${encodeURIComponent(detail)}`) : undefined)
  const schedule = plans.data?.find(item => item.id === scheduleKey)
  const active = view === 'history' ? history : tasks
  const reload = () => { tasks.refresh(); plans.refresh(); history.refresh(); run.refresh() }
  const planColumns: Column<RecordData>[] = [
    { key: 'id', title: 'Plan', cell: row => <><LinkRow href={href('tasks', `schedule:${string(row.id)}`)}>{label(row.id)}</LinkRow><small className="cell-sub">{label(row.workflow)}</small></> },
    { key: 'state', title: 'Durum', cell: row => badge(row.paused || !row.enabled ? 'disabled' : 'active') },
    { key: 'next_at', title: 'Sonraki', cell: row => row.manual ? 'Elle' : smallDate(row.next_at) },
    { key: 'last_at', title: 'Son çalıştırma', cell: row => smallDate(row.last_at) },
    { key: 'priority', title: 'Öncelik', cell: row => num(row.priority), numeric: true },
    { key: 'retries', title: 'Yeniden deneme sınırı', cell: row => num(row.retries), numeric: true },
  ]
  return <><PageTitle title="Görevler" detail="Çalıştırmalar, zamanlayıcı ve yeniden deneme geçmişi" actions={<Live asOf={view === 'plans' ? plans.asOf : active.asOf} stale={Boolean(active.error ?? plans.error)} refresh={reload} />} />
    <Tabs name="Görev görünümü" active={view} change={setView} items={[[ 'tasks', 'Çalıştırmalar'], ['plans', 'Zamanlanan planlar'], ['history', 'Zamanlayıcı geçmişi']]} />
    <Panel>{view !== 'plans' && <div className="filters"><Search value={filters.values.q} placeholder="Görev veya iş akışı ara" onChange={value => filters.set('q', value)} />
      <Select title="Durum" all="Tümü" value={filters.values.state} options={options(view === 'tasks' ? taskStates : ['active', 'retry', 'succeeded', 'failed', 'cancelled', 'skipped'])} onChange={value => filters.set('state', value)} />
      {view === 'history' && <Select title="Plan" all="Tümü" value={filters.values.schedule} options={(plans.data ?? []).map(item => [string(item.id), label(item.id)])} onChange={value => filters.set('schedule', value)} />}
    </div>}
      {view === 'plans' ? <RemoteContent remote={plans}>{items => <Table rows={items} columns={planColumns} rowKey={rowId} />}</RemoteContent> :
        <RemoteContent remote={active}>{data => <><Table rows={data.items} columns={view === 'tasks' ? taskColumns : occurrenceColumns} rowKey={rowId}
          onSort={filters.sort} sort={String(filters.values.sort)} direction={String(filters.values.direction)} /><Pagination page={data} change={value => filters.set('page', value)} /></>}</RemoteContent>}
    </Panel>
    {scheduleKey && <Drawer title={label(scheduleKey)} overline="Zamanlayıcı planı" close={close}>{schedule ? <>
      <Facts items={[[ 'İş akışı', label(schedule.workflow)], ['Sonraki', dateTime(schedule.next_at)], ['Son çalıştırma', dateTime(schedule.last_at)],
        ['Öncelik', num(schedule.priority)], ['Kaçırılan zaman politikası', label(schedule.policy)], ['Yeniden denemeler', num(schedule.retries)]]} />
      <ActionForm choices={[schedule.paused ? 'resume' : 'pause']} target={scheduleKey} done={reload} />
    </> : <RemoteContent remote={plans}>{() => <Empty text="Plan kaydı bulunamadı." />}</RemoteContent>}</Drawer>}
    {detail && !scheduleKey && <Drawer title="Görev ayrıntısı" overline={short(detail, 18)} close={close}><RemoteContent remote={run}>{data => {
      const item = object(data.run)
      const nodes = rows(data.nodes), attempts = rows(data.attempts)
      return <><Facts items={[[ 'İş akışı', label(item.workflow)], ['Durum', badge(item.status)], ['Oluşturuldu', dateTime(item.created_at)],
        ['Başlatıldı', dateTime(item.started_at)], ['Süre', duration(item.elapsed_seconds)], ['Öncelik', num(item.priority)],
        ['Korelasyon', <a href={`#activity?correlation=${encodeURIComponent(string(item.correlation_id))}`}>{string(item.correlation_id)}</a>], ['Hata kodu', string(item.error)]]} />
        <ActionForm choices={strings(data.actions)} target={detail} done={reload} />
        <Panel title="İş akışı adımları"><ol className="steps">{nodes.map(node => {
          const recent = attempts.filter(item => item.node === node.id).at(-1)
          return <li key={string(node.id)}><span>{label(node.id)}</span>{recent ? badge(recent.status) : <span className="muted-text">Deneme kaydı yok</span>}
            {Boolean(node.next) && <small>Sonraki adım · {label(node.next)}</small>}</li>
        })}</ol>{!nodes.length && <Empty />}</Panel>
        <Panel title="Görev girdisi"><Structured value={data.input} /></Panel><Panel title="Yapılandırılmış çıktı"><Structured value={data.output} /></Panel>
        <Panel title="Denemeler ve işlem kayıtları"><Structured value={{ denemeler: data.attempts, olaylar: data.events }} /></Panel>
      </>
    }}</RemoteContent></Drawer>}
  </>
}

export function ActivityPage({ detail, close, initialCorrelation }: PageProps & { initialCorrelation?: string }) {
  const filters = useFilters('activity', { start: localDay(1) })
  const remote = useRemote<Page>(endpoint('/activity', { ...filters.values, correlation: filters.values.correlation || initialCorrelation }), 8_000)
  const event = remote.data?.items.find(row => row.id === detail)
  const exportRows = () => {
    if (!remote.data) return
    const url = URL.createObjectURL(new Blob([JSON.stringify(remote.data.items, null, 2)], { type: 'application/json' }))
    const link = document.createElement('a'); link.href = url; link.download = `agentcore-aktivite-${localDay()}.json`; link.click()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  }
  const columns: Column<RecordData>[] = [
    { key: 'at', title: 'Zaman', sortable: true, cell: row => smallDate(row.at) },
    { key: 'event', title: 'Olay', cell: row => <LinkRow href={href('activity', row.id)}>{label(row.event)}</LinkRow> },
    { key: 'severity', title: 'Düzey', cell: row => badge(row.severity) },
    { key: 'source', title: 'Kaynak', cell: row => label(row.provider ?? row.agent ?? row.source) },
    { key: 'workflow', title: 'İş akışı', cell: row => row.task && row.workflow ? <LinkRow href={href('tasks', row.task)}>{label(row.workflow)}</LinkRow> : label(row.workflow) },
    { key: 'status', title: 'Durum', cell: row => row.status ? badge(row.status) : '—' },
  ]
  return <><PageTitle title="Aktivite ve Loglar" detail="Zamanlayıcı, yürütme ve sağlayıcı olayları" actions={<Live asOf={remote.asOf} stale={Boolean(remote.error)} refresh={remote.refresh} />} />
    <Panel><div className="filters wrap"><Search placeholder="Olay veya iş akışı ara" value={filters.values.q} onChange={value => filters.set('q', value)} />
      <Select title="Düzey" all="Tümü" value={filters.values.severity} options={options(['info', 'warning', 'error'])} onChange={value => filters.set('severity', value)} />
      <Select title="Sağlayıcı" all="Tümü" value={filters.values.provider} options={options(['gemini', 'groq', 'openrouter', 'ollama'])} onChange={value => filters.set('provider', value)} />
      <DateFields values={filters.values} set={filters.set} /><button className="btn" disabled={!remote.data?.items.length} onClick={exportRows}>Sayfayı dışa aktar</button>
    </div><details className="advanced-filters"><summary>Ayrıntılı filtreler</summary><div className="filters wrap">{[
      ['agent', 'Agent kimliği'], ['workflow', 'İş akışı kimliği'], ['task', 'Görev kimliği'], ['category', 'Araştırma kategorisi'], ['correlation', 'Korelasyon kimliği'],
    ].map(([key, name]) => <Search key={key} placeholder={name} value={filters.values[key] ?? (key === 'correlation' ? initialCorrelation : '')} onChange={value => filters.set(key, value)} />)}</div></details>
    <RemoteContent remote={remote}>{data => <><Table rows={data.items} columns={columns} rowKey={rowId} onSort={filters.sort} sort={String(filters.values.sort)} direction={String(filters.values.direction)} />
      <Pagination page={data} change={value => filters.set('page', value)} /></>}</RemoteContent></Panel>
    {detail && <Drawer title={label(event?.event)} overline="Olay ayrıntısı" close={close}>{event ? <>
      <Facts items={[[ 'Zaman', dateTime(event.at)], ['Düzey', badge(event.severity)], ['Durum', badge(event.status)],
        ['Kaynak', label(event.source)], ['Agent', label(event.agent)], ['Sağlayıcı', label(event.provider)], ['Korelasyon', string(event.correlation)]]} />
      {Boolean(event.task) && <LinkRow href={href('tasks', event.task)}>İlgili görevi aç <ArrowUpRight size={15} /></LinkRow>}
    </> : <Empty text="Olay bu sayfanın güncel görünümünde bulunmuyor." />}</Drawer>}
  </>
}

function Efficiency({ data, refresh }: { data: RecordData; refresh: () => void }) {
  const [group, setGroup] = useState('model')
  const premium = object(data.premium), limits = object(premium.limits), decisions = object(data.decisions)
  const cash = (value: unknown) => usd(Number(value ?? 0))
  return <div className="dashboard-stack">
    <Panel title="Ücretsiz yapay zekâ kullanımı" subtitle="Yeni ölçüm kayıtları ve doğrulanan sonuçlar">
      <Facts items={[
        ['Gerçek istek', num(data.physical_requests)], ['Doğrulanan yanıt', num(data.validated)],
        ['Giriş / çıkış tokenı', `${num(data.input_tokens)} / ${num(data.output_tokens)}`],
        ['İstek başına token', num(data.average_tokens, 1)], ['Fiyatı doğrulanamayan istek', num(data.unknown_cost)],
        ['Önbellekten karşılanan', num(decisions.cache_hit ?? 0)],
        ['Eşzamanlı eşdeğer istek engellendi', num(decisions.duplicate_in_flight ?? 0)],
        ['Tekrarlı geçiş engellendi', num(decisions.duplicate_fallback ?? 0)],
        ['Sonlandırılan veya önlenen döngü', num((numeric(decisions.research_loop_stopped) ?? 0) + (numeric(decisions.duplicate_tool_call) ?? 0))],
        ['Geçici devre kesici engeli', num(decisions.circuit_open ?? 0)],
        ['Önceki başarısızlık sonrası sağlayıcı geçişi', num(data.fallbacks)],
        ['Önbellekle tahmini kazanılan giriş tokenı', num(data.estimated_cached_input_tokens)],
        ['Deneye bağlanan sağlayıcı katkısı', Object.entries(object(data.successful_experiments)).map(([key, value]) => `${label(key)} ${num(value)}`).join(' · ') || 'Ölçüm bekleniyor'],
      ]} />
    </Panel>
    {Boolean(data.benchmark) && <Panel title="Ölçülen istem tasarrufu" subtitle="Yerel modelde aynı üç sentetik araştırma sorusu, ikişer deneme">
      <Table<RecordData> rows={Object.entries(object(data.benchmark)).map(([phase, value]) => ({ phase, ...object(value) }))} rowKey={rowId} columns={[
        { key: 'phase', title: 'Akış', cell: row => row.phase === 'old' ? 'Önceki' : 'Güncel' },
        { key: 'requests', title: 'Gerçek istek', numeric: true, cell: row => num(row.requests) },
        { key: 'completed', title: 'Tamamlanan', cell: row => `${num(row.completed)} / ${num(row.cases)}` },
        { key: 'tokens', title: 'Giriş / çıkış tokenı', cell: row => `${num(row.input_tokens)} / ${num(row.output_tokens)}` },
        { key: 'latency', title: 'Ortanca süre', numeric: true, cell: row => `${num(row.median_ms)} ms` },
      ]} />
    </Panel>}
    <Panel title="Ücretli araştırma bütçesi" subtitle="Günlük bütçe UTC gece yarısında ayrılır">
      <Facts items={[
        ['Politika', premium.mode === 'FREE_FIRST' ? 'Önce ücretsiz' : 'Yalnız ücretsiz rutin kullanım'],
        ['Ücretli inceleme', premium.premium_enabled ? 'Onaylı plan açık' : premium.mode === 'FREE_FIRST'
          ? 'Gerekirse ayrı iş onayıyla' : 'Açık onaylı plan yok'],
        ['Acil durdurma', premium.emergency_stop ? 'Etkin' : 'Beklemede'],
        ['Deney / günlük / görev sınırı', `${cash(limits.total)} / ${cash(limits.daily)} / ${cash(limits.task)}`],
        ['Gerçekleşen / ayrılan', `${cash(premium.actual_usd)} / ${cash(premium.reserved_usd)}`],
        ['Kalan deney / günlük', `${cash(premium.remaining_usd)} / ${cash(premium.daily_remaining_usd)}`],
      ]} />
      {!premium.emergency_stop && <ActionForm choices={['stop_premium']} target="premium" done={refresh} />}
      <small>Daha önce sağlayıcıya ulaşan istekler sonradan faturalandırılabilir.</small>
      {Object.entries(object(premium.rejected)).map(([key, value]) => <small key={key} className="cell-sub">{label(key)} · {num(value)}</small>)}
    </Panel>
    {Boolean(object(premium.transfer).plan) && (() => {
      const transfer = object(premium.transfer), plan = object(transfer.plan)
      const tracks = object(transfer.tracks), objectives = object(transfer.objectives)
      const baseline = object(transfer.baseline), comparison = object(transfer.comparison)
      const application = object(transfer.application), decisions = rows(application.decisions)
      const titles: Record<string, string> = { architecture: 'Mimari ve yöntem', statistics: 'İstatistik araştırması', independent: 'Bağımsız inceleme' }
      const reviewStates: Record<string, string> = { validated_review: 'Yanıt doğrulandı', invalid_review: 'Yanıt doğrulanamadı', awaiting_receipt: 'Makbuz bekleniyor', ready_for_manual_run: 'Hazır', awaiting_authorization: 'Yerel onay bekleniyor' }
      const decisionStates: Record<string, string> = { implemented: 'Uygulandı', experimental: 'Deneysel', deferred: 'Ertelendi', unsupported: 'Desteklenmedi' }
      return <Panel title="Tek seferlik bilgi aktarımı" subtitle={transfer.settled ? 'Ücretli istekler sonuçlandı' : transfer.authorized ? 'Yerel operatör onayı kaydedildi' : 'Hazır · Etkinleştirme onayı bekleniyor'}>
        <Facts items={[
          ['Plan', short(plan.plan, 16)], ['Fiyat kontrolü', dateTime(plan.verified_at, 'precise')],
          ['Korunan rezerv', cash(transfer.protected_reserve_usd)], ['Günlük üst sınır', cash(plan.daily_usd)],
        ]} />
        {Boolean(transfer.baseline) && <details><summary>Yerel model ölçümü</summary>
          <Facts items={[
            ['Sabit değerlendirme vakası', num(baseline.cases)],
            ['Geçerli yanıt', `${num(baseline.valid)}${transfer.comparison ? ` → ${num(comparison.valid)}` : ''}`],
            ['Beklenen seçim', `${num(baseline.grounded_selection)}${transfer.comparison ? ` → ${num(comparison.grounded_selection)}` : ''}`],
            ['Giriş tokenı', `${num(baseline.input_tokens)}${transfer.comparison ? ` → ${num(comparison.input_tokens)}` : ''}`],
            ['Çıkış tokenı', `${num(baseline.output_tokens)}${transfer.comparison ? ` → ${num(comparison.output_tokens)}` : ''}`],
            ['Ortanca süre', `${num(baseline.median_ms)}${transfer.comparison ? ` → ${num(comparison.median_ms)}` : ''} ms`],
          ]} />
        </details>}
        <Table rows={rows(plan.planned_tracks)} rowKey={(row, i) => string(row.track, String(i))} columns={[
          { key: 'track', title: 'Çalışma', cell: row => titles[string(row.track)] },
          { key: 'model', title: 'Model ve sağlayıcı', cell: row => <>{string(row.model)}<small className="cell-sub">{string(row.provider)} · {string(row.revision)}</small></> },
          { key: 'token', title: 'USD / milyon giriş ve çıkış', cell: row => `${cash(row.prompt_per_million)} / ${cash(row.completion_per_million)}` },
          { key: 'estimate', title: 'İstek tahmini / çalışma tavanı', cell: row => `${cash(row.release_plan_estimate)} / ${cash(row.track_ceiling)}` },
          { key: 'spend', title: 'Harcanan / ayrılan', cell: row => {
            const track = object(tracks[string(row.track)])
            return `${cash(track.spent_usd)} / ${cash(track.reserved_usd)}`
          } },
          { key: 'results', title: 'Amaç ve bulgular', cell: row => {
            const track = object(tracks[string(row.track)]), findings = rows(track.recommendations)
            return <details><summary>{reviewStates[string(track.status)] ?? 'Amaç'}{findings.length ? ` · ${num(findings.length)} öneri` : ''}</summary>
              <p>{string(objectives[string(row.track)])}</p>
              {findings.map((finding, index) => <small className="cell-sub" key={index}>{string(finding.title)} · {label(finding.status)}</small>)}
            </details>
          } },
        ]} />
        {decisions.length > 0 && <details><summary>Uygulanan yöntemler ve açık konular</summary>
          <Table rows={decisions} rowKey={(row, index) => string(row.title, String(index))} columns={[
            { key: 'title', title: 'Yöntem', cell: row => <>{string(row.title)}{Boolean(row.version) && <small className="cell-sub">{string(row.version)}</small>}</> },
            { key: 'state', title: 'Durum', cell: row => decisionStates[string(row.state)] ?? string(row.state) },
            { key: 'evidence', title: 'Doğrulama', cell: row => string(row.evidence) },
          ]} />
        </details>}
      </Panel>
    })()}
    <Panel title="Kullanım dökümü"><Select title="Grupla" value={group} options={[[ 'model', 'Model'], ['agent', 'Ajan'], ['task', 'Araştırma görevi']]} onChange={setGroup} />
      <Table rows={rows(data.groups).filter(row => row.group === group)} rowKey={rowId} columns={[
        { key: 'name', title: 'Kapsam', cell: row => <>{group === 'task' ? label(row.purpose) : label(row.name)}<small className="cell-sub">{label(row.provider)}{group === 'task' && row.name !== row.purpose ? ` · ${short(row.name, 10)}` : ''}</small></> },
        { key: 'requests', title: 'Gerçek istek', numeric: true, cell: row => num(row.requests) },
        { key: 'ok', title: 'Doğrulanan', numeric: true, cell: row => num(row.validated) },
        { key: 'tokens', title: 'Giriş / çıkış tokenı', cell: row => `${num(row.input_tokens)} / ${num(row.output_tokens)}` },
        { key: 'cost', title: 'Ölçülen maliyet', cell: row => <>{usd(row.cost_usd)}<small className="cell-sub">{num(row.unknown_cost)} belirsiz</small></> },
      ]} />
    </Panel>
    <Panel title="Yapılandırılmış yanıt devreleri"><Table rows={rows(data.circuits)} rowKey={rowId} columns={[
      { key: 'model', title: 'Model', cell: row => <>{label(row.provider)} · {string(row.model)}</> },
      { key: 'purpose', title: 'İş türü', cell: row => label(row.purpose) },
      { key: 'status', title: 'Son durum', cell: row => label(row.last_outcome) },
      { key: 'recovery', title: 'Yeniden kontrol zamanı', cell: row => dateTime(row.recovery_at) },
    ]} /></Panel>
  </div>
}

export function UsagePage({ detail, close }: PageProps) {
  const [view, setView] = useState('usage')
  const filters = useFilters('usage', { start: localDay(6), end: localDay() })
  const summary = useRemote<RecordData>(endpoint('/usage', { start: filters.values.start, end: filters.values.end }), 20_000)
  const efficiency = useRemote<RecordData>(view === 'efficiency' ? endpoint('/efficiency', { start: filters.values.start, end: filters.values.end }) : undefined, 25_000)
  const ledger = useRemote<Page>(endpoint('/calls', filters.values), 14_000)
  const coverage = useRemote<RecordData>(endpoint(`${football}/coverage`), 60_000)
  const call = useRemote<RecordData | null>(detail ? endpoint(`/calls/${encodeURIComponent(detail)}`) : undefined)
  const providers = rows(summary.data?.providers)
  const choices = [...new Set([...Object.keys(object(summary.data?.models)), ...providers.map(row => string(row.provider)), 'pitchapi'])]
  const history = new Map<string, Point>()
  for (const row of rows(summary.data?.history)) {
    if (filters.values.provider && filters.values.provider !== row.provider) continue
    const day = string(row.day, '').slice(0, 10)
    const current = history.get(day) ?? { label: day.slice(5).split('-').reverse().join('.'), value: 0, extra: 0 }
    current.value += numeric(row.successful) ?? 0
    current.extra = (current.extra ?? 0) + (numeric(row.failed) ?? 0)
    history.set(day, current)
  }
  const columns: Column<RecordData>[] = [
    { key: 'at', title: 'Zaman', sortable: true, cell: row => <LinkRow href={href('usage', row.id)}>{dateTime(row.at)}</LinkRow> },
    { key: 'provider', title: 'Sağlayıcı', sortable: true, cell: row => label(row.provider) },
    { key: 'model', title: 'Model', sortable: true, cell: row => <>{string(row.model)}<small className="cell-sub">{label(row.purpose)}</small></> },
    { key: 'status', title: 'Sonuç', sortable: true, cell: row => <>{badge(row.status)}{row.fallback && <small className="cell-sub">Geçiş · {label(row.fallback_reason)}</small>}</> },
    { key: 'tokens', title: 'Giriş / çıkış', numeric: true, cell: row => `${num(row.input_tokens)} / ${num(row.output_tokens)}` },
    { key: 'duration_ms', title: 'Gecikme', sortable: true, numeric: true, cell: row => row.duration_ms === null ? '—' : `${num(row.duration_ms)} ms` },
    { key: 'cost', title: 'Maliyet', numeric: true, cell: row => usd(row.cost_usd) },
  ]
  return <><PageTitle title="API ve Kotalar" detail="Gerçek kullanım, sağlayıcı geçişleri ve ölçülen ücretsiz sınırlar" actions={<><Badge value="healthy">{summary.data?.policy === 'FREE_FIRST' ? 'Önce ücretsiz' : 'FREE_ONLY'}</Badge><Live asOf={ledger.asOf} stale={Boolean(ledger.error)} refresh={() => { ledger.refresh(); summary.refresh(); coverage.refresh(); efficiency.refresh() }} /></>} />
    <Tabs active={view} change={setView} name="API kullanımı görünümü" items={[[ 'usage', 'Kota ve istekler'], ['efficiency', 'Yapay zekâ verimliliği ve bütçe']]} />
    {view === 'efficiency' ? <RemoteContent remote={efficiency}>{data => <Efficiency data={data} refresh={efficiency.refresh} />}</RemoteContent> : <>
    <div className="dashboard-stack"><div className="filters standalone wrap"><Select title="Sağlayıcı" all="Tümü" value={filters.values.provider} options={options(choices)} onChange={value => filters.set('provider', value)} />
      <DateFields values={filters.values} set={filters.set} /><Search placeholder="Model veya sonuç ara" value={filters.values.q} onChange={value => filters.set('q', value)} /></div>
      <RemoteContent remote={summary}>{data => <><div className="provider-grid">{choices.filter(id => id !== 'pitchapi' && (!filters.values.provider || id === filters.values.provider)).map(id => {
        const entry = providers.find(row => row.provider === id)
        const catalog = object(data.models)[id]
        return <Panel key={id} title={label(id)} extra={<Network size={18} />}><Facts items={[
          ['İstekler', num(entry?.calls)], ['Başarılı / başarısız', `${num(entry?.successful)} / ${num(entry?.failed)}`],
          ['Giriş / çıkış tokenı', `${num(entry?.input_tokens)} / ${num(entry?.output_tokens)}`],
          ['Ortalama gecikme', entry?.latency_ms == null ? '—' : `${num(entry.latency_ms)} ms`],
          ['Ölçülen maliyet', usd(entry?.cost_usd)], ['Belirsiz maliyet', num(entry?.unknown_cost)],
        ]} /><details className="sidebar-detail"><summary>Yapılandırılmış modeller</summary><Structured value={catalog ? Object.values(object(catalog)) : null} /></details></Panel>
      })}</div>
        {filters.values.provider !== 'pitchapi' && <Panel title="İstek geçmişi" subtitle="İstanbul saatine göre günlük doğrulanan ve başarısız çağrılar"><div className="chart-pad"><BarChart points={[...history.values()].slice(-45)} name="Sağlayıcı istek geçmişi" stacked /></div></Panel>}
        {filters.values.provider !== 'pitchapi' && <Panel title="Gözlenen kota pencereleri" subtitle={`OpenRouter yerel politikası · günde ${num(object(data.openrouter_policy).requests_per_day)}, dakikada ${num(object(data.openrouter_policy).requests_per_minute)} istek`}>
          <Table rows={rows(data.quotas).filter(row => !filters.values.provider || row.provider === filters.values.provider)} rowKey={(row, i) => `${row.provider}:${row.model}:${i}`} columns={[
            { key: 'p', title: 'Sağlayıcı', cell: row => label(row.provider) }, { key: 'm', title: 'Model', cell: row => string(row.model) },
            { key: 'at', title: 'Gözlendi', cell: row => smallDate(row.at) }, { key: 's', title: 'Durum', cell: row => badge(row.state) },
            { key: 'q', title: 'Kalan / doğrulanmış sınır', cell: row => rows(row.limits).length ? <div>{rows(row.limits).map((limit, i) => <small className="cell-sub" key={i}>{label(limit.unit)} · {label(limit.window)} · {num(limit.remaining)} / {num(limit.limit)}{limit.reset_at ? ` · ${dateTime(limit.reset_at)}` : ''}</small>)}</div> : 'Bilinmiyor' },
          ]} /></Panel>}
      </>}</RemoteContent>
      {(filters.values.provider === 'pitchapi' || !filters.values.provider) && <Panel title="PitchAPI istekleri" subtitle="Sağlayıcı sayacı UTC gününde yenilenir">
        <RemoteContent remote={coverage}>{data => {
          const observed = rows(data.receipts)[0], requests = rows(data.quota).find(item => item.provider === 'pitchapi')
          return <Facts items={[[ 'İstek kaydı', num(requests?.requests)], ['Yerel günlük sınır', num(data.pitch_local_limit)],
            ['Sağlayıcıda gözlenen kalan', num(observed?.provider_remaining)], ['Son alım', dateTime(observed?.created_at)], ['Son durma nedeni', label(observed?.stop_reason)]]} />
        }}</RemoteContent></Panel>}
      {filters.values.provider !== 'pitchapi' && <Panel title="Çağrı kayıtları"><RemoteContent remote={ledger}>{data => <><Table rows={data.items} columns={columns} rowKey={rowId}
        onSort={filters.sort} sort={String(filters.values.sort)} direction={String(filters.values.direction)} /><Pagination page={data} change={value => filters.set('page', value)} /></>}</RemoteContent></Panel>}
    </div>
    </>}
    {detail && <Drawer title="Sağlayıcı işlem kaydı" overline={short(detail, 18)} close={close}><RemoteContent remote={call}>{data => data ? <>
      <Facts items={[[ 'Zaman', dateTime(data.at)], ['Sağlayıcı', label(data.provider)], ['Model', string(data.model)], ['Ücretsiz erişim doğrulaması', string(data.eligibility)], ['Çıkarım', num(data.inference)]]} />
      <Panel title="Güvenli işlem özeti"><Structured value={{ quota: data.quota, response: data.response }} /></Panel>
    </> : <Empty text="Bu çağrı için sağlayıcı yanıt özeti yok." />}</RemoteContent></Drawer>}
  </>
}

export const SystemIcon = Timer
export const ProviderIcon = ShieldCheck
export const ActivityIcon = TriangleAlert

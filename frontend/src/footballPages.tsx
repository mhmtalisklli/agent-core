import { ArrowRight, CalendarDays, CheckCheck, CircleDashed, Database, Layers3 } from 'lucide-react'
import { useState } from 'react'
import { endpoint, numeric, object, rows, string, type Page, type RecordData, useRemote } from './api'
import { DateFields, Drawer, Empty, Facts, LinkRow, Live, PageTitle, Pagination, Panel, RemoteContent,
  Search, Select, Stat, Structured, Table, Tabs, useFilters, type Column } from './components'
import { dateTime, num, percent, scoreline, short } from './format'
import { Badge } from './components'
import { label } from './labels'
import type { PageProps } from './corePages'

const football = '/football'
const href = (page: string, detail: unknown) => `#${page}?detail=${encodeURIComponent(string(detail, ''))}`
const rowId = (row: RecordData, index: number) => string(row.id ?? row.key, String(index))
const options = (value: string[]): [string, string][] => value.map(key => [key, label(key)])
const optionsFrom = (value: unknown): [string, string][] => Object.entries(object(value)).map(([key, name]) => [key, string(name)])
const modelOptions = (models: RecordData[]) => models.map(row => [string(row.key), `${label(row.version)} · ${short(row.key, 23)}`] as [string, string])

function ResultChances({ values }: { values: unknown }) {
  if (!Array.isArray(values) || values.length !== 3) return <span className="muted-text">—</span>
  const lead = values.indexOf(Math.max(...values))
  return <div className="result-chances">{values.map((value, index) => <div className={index === lead ? 'lead' : ''} key={index}>
    <span>{['Ev sahibi', 'Beraberlik', 'Deplasman'][index]}</span><b>{percent(value, true)}</b>
  </div>)}</div>
}

function SnapshotDetail({ record }: { record: RecordData }) {
  const adaptive = object(record.adaptive), baseline = object(record.baseline)
  const factors = object(record.factors)
  const consumed = object(record.consumed)
  const names = Object.keys(consumed)
  const [selection, setSelection] = useState('')
  const target = names.includes(selection) ? selection : names.includes('home_goals') ? 'home_goals' : names[0]
  const feature = object(consumed[target])
  const featureFields = Object.entries(object(feature.observed)).map<RecordData>(([id, data]) => ({ id, ...object(data) }))
  return <div className="detail-stack">
    <Facts items={[[ 'Kaydedildi', dateTime(record.created_at)], ['Bilgi kesimi', dateTime(record.cutoff)],
      ['Denetim', <Badge value={record.audited ? 'validated' : 'unknown'} />], ['Tür', record.mode === 'daily' ? 'Günlük araştırma' : 'Maç öncesi deney'],
      ['Tahmin vermeme nedeni', string(record.abstention)]]} />
    <div className="split-cards"><Panel title="Referans maç sonucu"><ResultChances values={object(baseline.probabilities).result} /></Panel>
      <Panel title="Çok faktörlü maç sonucu"><ResultChances values={object(adaptive.probabilities).result} /></Panel></div>
    {Object.keys(adaptive).length > 0 && <div className="related-links">
      <LinkRow href={href('models', `factor-challenger:${string(object(adaptive.identity).artifact)}`)}>Model belgesini aç <ArrowRight size={15} /></LinkRow>
      <span className="quiet">{string(adaptive.calibration)}</span>
    </div>}
    {names.length > 0 && <Panel title="Modelin kullandığı sayısal girdiler" subtitle="Analiz anında kaydedilen özellikler ve eksik değer göstergeleri">
      <div className="filters"><Select title="Hedef" value={target} options={options(names)} onChange={setSelection} />
        <span className="filter-info">{num(featureFields.length)} gözlenen girdi · {Array.isArray(feature.missing) ? num(feature.missing.length) : '—'} eksiklik göstergesi</span></div>
      <details className="inline-detail"><summary>Sayısal girdilerin tamamı</summary><Table rows={featureFields} rowKey={rowId} columns={[
        { key: 'id', title: 'Özellik', cell: row => <code>{string(row.id)}</code> }, { key: 'value', title: 'Ölçülen değer', cell: row => num(row.value, 6), numeric: true },
        { key: 'support', title: 'Destek', cell: row => num(row.support), numeric: true }, { key: 'available', title: 'Erişim zamanı', cell: row => dateTime(row.available_at) },
      ]} /></details><details className="inline-detail"><summary>Eksiklik göstergeleri ve olay eşikleri</summary><Structured value={{ eksikler: feature.missing, eşikler: feature.thresholds }} /></details>
    </Panel>}
    <Panel title="Faktör kullanılabilirliği" subtitle="Kaynak bilgisi ile sayısal kullanımı kayıt bazında inceleyin.">
      <details className="inline-detail"><summary>{num(Object.keys(factors).length)} faktörün durumu</summary><Table rows={Object.entries(factors).map<RecordData>(([id, data]) => ({ id, ...object(data) }))} rowKey={rowId} columns={[
        { key: 'id', title: 'Faktör', cell: row => <LinkRow href={href('factors', row.id)}>{label(row.id)}</LinkRow> },
        { key: 'source', title: 'Kaynak', cell: row => label(row.source) }, { key: 'state', title: 'Durum', cell: row => <Badge value={row.state} /> },
        { key: 'keys', title: 'Gözlenen özellikler', numeric: true, cell: row => Array.isArray(row.feature_keys) ? num(row.feature_keys.length) : '—' },
      ]} /></details>
    </Panel>
    <Panel title="Uzman katkıları ve senaryolar"><Structured value={{ katkılar: record.contributions, bağlam: record.context, senaryo: record.scenario, uyarılar: record.warnings }} /></Panel>
  </div>
}

function MatchView({ data }: { data: RecordData }) {
  const fixture = object(data.fixture), home = object(fixture.home), away = object(fixture.away)
  const snapshots = rows(data.snapshots)
  const [current, setCurrent] = useState('')
  const original = object(data.original)
  const selected = snapshots.find(row => row.record === current) ?? (original.record ? original : snapshots.at(-1))
  const actual = object(data.settled)
  return <><header className="match-title"><h3>{string(home.name)} <span>–</span> {string(away.name)}</h3><span>{string(data.competition_name)} · {dateTime(fixture.kickoff)}</span></header>
    <Facts items={[[ 'Statü', <Badge value={fixture.status} />], ['Sonuç', scoreline(actual.score ?? fixture.result)],
      ['İlk yarı', scoreline(actual.half_time ?? object(fixture.result).half_time)], ['Sezon', string(fixture.season)],
      ['İlk araştırma kaydı', dateTime(original.created_at)], ['Uzlaşma', actual.forecast ? 'Doğrulandı' : 'Bekliyor']]} />
    <Panel title="Kaynak ve gözlenen istatistikler"><Structured value={{ kaynak: fixture.source, ikinci_kaynak: fixture.corroboration,
      alan_kaynakları: fixture.field_sources, istatistikler: data.observed_statistics, doğrulama: data.evidence }} /></Panel>
    {selected ? <><div className="filters standalone"><Select title="Maç öncesi araştırma kaydı" value={selected.record}
      options={snapshots.map(row => [string(row.record), `${dateTime(row.created_at)}${row.record === original.record ? ' · İlk doğrulanmış kayıt' : ''}`])} onChange={setCurrent} /></div>
      <SnapshotDetail key={string(selected.record)} record={selected} /></> : <Empty text="Bu maç için saklanmış maç öncesi araştırma bulunamadı." />}
    <Panel title="Orijinal araştırmanın olay değerlendirmesi"><Table rows={rows(data.evaluations)} rowKey={row => string(row.event)} columns={[
      { key: 'event', title: 'Olay', cell: row => label(row.event) },
      { key: 'correct', title: 'Değerlendirme', cell: row => <Badge value={row.correct ? 'succeeded' : 'failed'}>{row.correct ? 'İsabetli' : 'İsabetsiz'}</Badge> },
      { key: 'loss', title: 'Deneysel log kaybı', cell: row => num(row.loss, 4), numeric: true },
      { key: 'reference_loss', title: 'Referans log kaybı', cell: row => num(row.reference_loss, 4), numeric: true },
    ]} /></Panel>
    <Panel title="İlgili öğrenme kayıtları"><Structured value={data.learning} /></Panel>
  </>
}

export function FootballPage({ detail, close }: PageProps) {
  const [period, setPeriod] = useState('today')
  const filters = useFilters(`fixtures:${period}`, { direction: period === 'today' ? 'asc' : 'desc' })
  const remote = useRemote<Page & { competitions: RecordData }>(endpoint(`${football}/fixtures`, { ...filters.values, view: period }), 20_000)
  const categories = useRemote<RecordData[]>(endpoint(`${football}/categories`), 60_000)
  const models = useRemote<Page>(endpoint(`${football}/models`, { size: 100 }), 45_000)
  const detailRemote = useRemote<RecordData>(detail ? endpoint(`${football}/fixtures/${encodeURIComponent(detail)}`) : undefined, 40_000)
  const columns: Column<RecordData>[] = [
    { key: 'kickoff', title: 'Başlama · TSİ', sortable: true, cell: row => row.kickoff ? dateTime(row.kickoff) : `${dateTime(row.source_date, 'date')} · saat eksik` },
    { key: 'competition', title: 'Organizasyon', sortable: true, cell: row => label(row.competition) },
    { key: 'home', title: 'Maç', sortable: true, cell: row => <><LinkRow href={href('football', row.id)}>{string(row.home)} – {string(row.away)}</LinkRow><small className="cell-sub">{row.season as string}</small></> },
    { key: 'status', title: 'Durum', sortable: true, cell: row => <Badge value={row.status} /> },
    { key: 'result', title: 'Skor', numeric: true, cell: row => <>{scoreline(row.settled_score ?? row.result)}{Array.isArray(row.settled_half) && <small className="cell-sub">İY {scoreline(row.settled_half)}</small>}</> },
    { key: 'research', title: 'Araştırma kaydı', sortable: true, cell: row => row.record ? <><LinkRow href={href('football', row.id)}>{string(row.model)}</LinkRow><small className="cell-sub">{dateTime(row.researched_at)}</small></> : '—' },
    { key: 'evaluation', title: 'Uzlaşma', sortable: true, cell: row => <Badge value={row.evaluation} /> },
    { key: 'completeness', title: 'Veri kapsamı', cell: row => <Badge value={row.completeness} /> },
  ]
  return <><PageTitle title="Futbol" detail="On organizasyonun maç takvimi ve özgün araştırma kayıtları" actions={<Live asOf={remote.asOf} stale={Boolean(remote.error)} refresh={remote.refresh} />} />
    <Tabs active={period} change={setPeriod} name="Maç dönemi" items={[[ 'today', 'Bugünün maçları'], ['yesterday', 'Dünün maçları'], ['all', 'Tarihsel maçlar']]} />
    <Panel><div className="filters wrap">
      <Search placeholder="Takım veya organizasyon ara" value={filters.values.q} onChange={value => filters.set('q', value)} />
      <Select title="Organizasyon" all="Tümü" value={filters.values.competition} onChange={value => filters.set('competition', value)} options={options(Object.keys(object(remote.data?.competitions)))} />
      <Select title="Maç durumu" all="Tümü" value={filters.values.state} onChange={value => filters.set('state', value)} options={options(['scheduled', 'listed', 'finished', 'postponed', 'cancelled', 'abandoned', 'unknown'])} />
      {period === 'all' && <DateFields values={filters.values} set={filters.set} />}
    </div><details className="advanced-filters"><summary>Araştırma, sezon ve kapsam filtreleri</summary><div className="filters wrap">
      <Search placeholder="Sezon (2026-27)" value={filters.values.season} onChange={value => filters.set('season', value)} />
      <Select title="Model" all="Tümü" options={modelOptions(models.data?.items ?? [])} value={filters.values.model} onChange={value => filters.set('model', value)} />
      <Select title="İstatistik kategorisi" all="Tümü" options={options((categories.data ?? []).map(item => string(item.id)))} value={filters.values.category} onChange={value => filters.set('category', value)} />
      <Select title="Uzlaşma" all="Tümü" options={options(['settled', 'pending', 'abstained', 'unavailable', 'quarantined'])} value={filters.values.evaluation} onChange={value => filters.set('evaluation', value)} />
      <Select title="Veri kapsamı" all="Tümü" options={options(['complete', 'partial', 'missing'])} value={filters.values.completeness} onChange={value => filters.set('completeness', value)} />
      <button className="btn" onClick={filters.reset}>Filtreleri temizle</button>
    </div></details><RemoteContent remote={remote}>{data => <><Table rows={data.items} rowKey={rowId} columns={columns} onSort={filters.sort}
      sort={String(filters.values.sort)} direction={String(filters.values.direction)} /><Pagination page={data} change={value => filters.set('page', value)} /></>}</RemoteContent></Panel>
    {detail && <Drawer title="Maç ayrıntısı" overline="Futbol araştırması" close={close}><RemoteContent remote={detailRemote}>{data => <MatchView key={detail} data={data} />}</RemoteContent></Drawer>}
  </>
}

export function CoveragePage({ detail, close }: PageProps) {
  const filters = useFilters('coverage')
  const remote = useRemote<RecordData>(endpoint(`${football}/coverage`, filters.values), 35_000)
  return <><PageTitle title="Veri Merkezi" detail="Kanonik maç kapsamı, PitchAPI ilerlemesi ve kaynak kalitesi" actions={<Live asOf={remote.asOf} stale={Boolean(remote.error)} refresh={remote.refresh} />} />
    <RemoteContent remote={remote}>{data => {
      const canonical = rows(data.canonical), pitch = rows(data.pitch), latest = rows(data.receipts)[0]
      const sum = (items: RecordData[], key: string) => items.reduce((total, row) => total + (numeric(row[key]) ?? 0), 0)
      return <div className="dashboard-stack">
        <div className="filters standalone"><Select title="Organizasyon" all="Tümü" value={filters.values.competition} onChange={value => filters.set('competition', value)} options={optionsFrom(data.competitions)} />
          <Search placeholder="Sezon (2026-27)" value={filters.values.season} onChange={value => filters.set('season', value)} /></div>
        <div className="stat-grid">
          <Stat name="Kanonik maç" value={num(sum(canonical, 'fixtures'))} icon={<Database size={20} />} detail={`Seçilen kapsam · ${num(sum(canonical, 'results'))} skor`} />
          <Stat name="Tamamlanmış maç" value={num(sum(canonical, 'completed'))} icon={<CalendarDays size={20} />} color="green" detail={`${num(sum(canonical, 'half_time'))} ilk yarı skoru`} />
          <Stat name="Kayıtlı PitchAPI işlemi" value={num(sum(pitch, 'completed'))} icon={<CheckCheck size={20} />} color="violet" detail={`Son istek grubu ${dateTime(latest?.created_at, 'time')}`} />
          <Stat name="Kalan uygun PitchAPI işlemi" value={num(sum(pitch, 'pending'))} icon={<CircleDashed size={20} />} color="amber" detail="Maç ve alan bazında" />
        </div>
        <Panel title="Organizasyon kapsamı" subtitle="Başlama, final ve ilk yarı sütunları kanonik kayıtlardan ölçülür."><Table rows={canonical} rowKey={row => `${row.competition}:${row.season}`} columns={[
          { key: 'c', title: 'Organizasyon', cell: row => <LinkRow href={href('coverage', `${row.competition}:${row.season}`)}>{string(object(data.competitions)[string(row.competition)])}</LinkRow> },
          { key: 's', title: 'Sezon', cell: row => string(row.season) },
          ...([['fixtures', 'Maç'], ['completed', 'Biten'], ['kickoff', 'Başlama'], ['results', 'Skor'], ['half_time', 'İY skoru'], ['canonical_stats', 'İstatistik']] as const).map(([key, title]) => ({ key, title, numeric: true, cell: (row: RecordData) => num(row[key]) })),
          { key: 'last', title: 'Son gözlem', cell: row => dateTime(row.last_at) },
        ]} /></Panel>
        <Panel title="PitchAPI ayrıntı kapsamı" subtitle="Sayılar, ilgili alanda kayıt bulunan benzersiz kaynak maçlarını gösterir."><Table rows={pitch} rowKey={row => `${row.competition}:${row.season}`} columns={[
          { key: 'c', title: 'Organizasyon', cell: row => <LinkRow href={href('coverage', `${row.competition}:${row.season}`)}>{label(row.competition)}</LinkRow> },
          { key: 's', title: 'Sezon', cell: row => string(row.season) },
          ...([['stats', 'İstatistik'], ['players', 'Oyuncu'], ['confirmed_lineups', 'İlk 11'], ['events', 'Olay'], ['shots', 'Şut'], ['xg', 'xG']] as const).map(([key, title]) => ({
            key, title, numeric: true, cell: (row: RecordData) => num(object(row.details)[key] ?? 0),
          })), { key: 'pending', title: 'Kalan alan', cell: row => num(row.pending), numeric: true },
        ]} /></Panel>
        <div className="split-cards"><Panel title="Son alım kayıtları"><Table rows={rows(data.receipts).slice(0, 10)} rowKey={rowId} columns={[
          { key: 'date', title: 'Zaman', cell: row => dateTime(row.created_at) },
          { key: 'req', title: 'İstek', cell: row => num(row.attempted), numeric: true },
          { key: 'remaining', title: 'Kalan kota', cell: row => num(row.provider_remaining), numeric: true },
          { key: 'reason', title: 'Durum', cell: row => label(row.stop_reason) },
        ]} /></Panel><Panel title="Kaynak kalitesi ve uzlaşma"><Facts items={[[ 'Son kapsam raporu', dateTime(data.source_report_at)],
          ['Sağlayıcıda eksik kategoriler', Array.isArray(data.unavailable) ? data.unavailable.map(label).join(' · ') : '—']]}/><Structured value={data.quality} /></Panel></div>
      </div>
    }}</RemoteContent>
    {detail && <Drawer title="Organizasyon kapsamı" overline={detail} close={close}><RemoteContent remote={remote}>{data => {
      const canonical = rows(data.canonical).find(item => `${item.competition}:${item.season}` === detail)
      const acquisition = rows(data.pitch).find(item => `${item.competition}:${item.season}` === detail)
      const sources = rows(data.sources).filter(item => `${item.competition}:${item.season}` === detail)
      return <><Panel title="Kanonik veri"><Structured value={canonical} /></Panel><Panel title="PitchAPI alanları ve eşleştirme"><Structured value={acquisition} /></Panel>
        <Panel title="Sağlayıcı kalitesi, diziliş ve diğer alanlar"><Structured value={sources} /></Panel></>
    }}</RemoteContent></Drawer>}
  </>
}

export const FootballIcon = Layers3

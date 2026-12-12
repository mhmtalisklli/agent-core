import { ArrowRight, CalendarDays, CheckCheck, CircleDashed, Database, Layers3 } from 'lucide-react'
import { useState } from 'react'
import { endpoint, numeric, object, rows, string, type Page, type RecordData, useRemote } from './api'
import { DateFields, Drawer, Empty, Facts, LinkRow, Live, PageTitle, Pagination, Panel, RemoteContent,
  Search, Select, Stat, Structured, Table, Tabs, useFilters, type Column } from './components'
import { dateTime, num, scoreline, short } from './format'
import { Badge } from './components'
import { label } from './labels'
import type { PageProps } from './corePages'
import { FootballDisclosure, ForecastSections, HistoricalEvaluation, missingReason, modelName, ModelStatus, researchName, type ResearchMeasurements } from './footballForecasts'
import { CategoryPreview, MatchPreview, VerifiedScore, VerificationPreview } from './fixtureBoard'

const football = '/football'
const href = (page: string, detail: unknown) => `#${page}?detail=${encodeURIComponent(string(detail, ''))}`
const rowId = (row: RecordData, index: number) => string(row.id ?? row.key, String(index))
const options = (value: string[]): [string, string][] => value.map(key => [key, label(key)])
const optionsFrom = (value: unknown): [string, string][] => Object.entries(object(value)).map(([key, name]) => [key, string(name)])
const modelOptions = (models: RecordData[]) => models.map(row => [string(row.key), `${label(row.version)} · ${short(row.key, 23)}`] as [string, string])

function EvaluationStatus({ value }: { value: unknown }) {
  if (value === 'settled') return <Badge value="settled">Sonuç doğrulandı</Badge>
  if (value === 'pending') return <Badge value="pending">Doğrulama bekliyor</Badge>
  if (value === 'quarantined') return <Badge value="quarantined">Kaynaklar çelişiyor</Badge>
  return <Badge value={value}>{value === 'unavailable' ? 'Değerlendirme yok' : label(value)}</Badge>
}

function SnapshotEvidence({ record }: { record: RecordData }) {
  const adaptive = object(record.adaptive)
  const factors = object(record.factors)
  const consumed = object(record.consumed)
  const names = Object.keys(consumed)
  const [selection, setSelection] = useState('')
  const target = names.includes(selection) ? selection : names.includes('home_goals') ? 'home_goals' : names[0]
  const feature = object(consumed[target])
  const featureFields = Object.entries(object(feature.observed)).map<RecordData>(([id, data]) => ({ id, ...object(data) }))
  return <div className="detail-stack">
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
    <Panel title="Kayıtlı model kanıtı"><Structured value={{ referans: record.baseline, çok_faktörlü: record.adaptive,
      kategori_durumları: record.category_reviews, birleşik_ortalamalar: record.reconciled_means,
      deneysel_goller: record.joint_goals, yarılar: record.period_probabilities, sayım_modelleri: record.count_forecasts,
      kayıtlı_sonuç: record.conclusion, tahmin_verilmeme_nedeni: record.abstention, model_eksikliği: record.missing_adaptive }} /></Panel>
  </div>
}

type MatchDetails = RecordData & {
  unified?: { created_at: string; cutoff: string; version: string; upcoming: boolean; measurements: ResearchMeasurements } | null
}

function CalendarEvidence({ record, home, away }: { record: RecordData; home: string; away: string }) {
  const evidence = object(record.calendar_pressure)
  const effects = Object.values(object(record.active_context_models)).flatMap(value =>
    Object.entries(object(object(value).effects)).flatMap(([target, list]) =>
      Object.entries(object(list)).filter(([name]) => !name.startsWith('control.')).map(([name, amount]) => ({ target, name, amount }))))
  return <Panel title="Maç takvimi ve dinlenme">
    <p className="quiet">Maç sayıları kayıtlı takvimi gösterir. Rotasyon ve oyuncu yorgunluğu doğrulanmış ölçüm bulunmadıkça tahmin edilmez.</p>
    <Table rows={[[home, 'home'], [away, 'away']].map<RecordData>(([team, side]) => ({ team, ...object(evidence[side]) }))}
      rowKey={row => string(row.team)} columns={[
        { key: 'team', title: 'Takım', cell: row => string(row.team) },
        { key: 'rest', title: 'Önceki maçtan bu maça', cell: row => row.rest_hours != null ? `${num(row.rest_hours, 1)} saat` : row.rest_days != null ? `${num(row.rest_days)} takvim günü` : 'Doğrulanmadı' },
        { key: 'load', title: 'Son 7 / 14 gün', cell: row => `${num(row.matches_7)} / ${num(row.matches_14)} maç` },
        { key: 'previous', title: 'Önceki Avrupa maçı', cell: row => row.previous_europe_hours != null ? `${num(row.previous_europe_hours, 1)} saat önce` : row.previous_europe ? string(object(row.previous_europe).day) : 'Kayıtlı değil' },
        { key: 'next', title: 'Sıradaki Avrupa maçı', cell: row => row.upcoming_europe_hours != null ? `${num(row.upcoming_europe_hours, 1)} saat sonra` : row.upcoming_europe ? string(object(row.upcoming_europe).day) : 'Doğrulanmadı' },
      ]} />
    {effects.length > 0 && <details className="inline-detail"><summary>Etkin modelin ölçülen katkıları</summary>
      <p className="quiet">Her sayı ilgili modelin beklenen olay sayısına uyguladığı logaritmik katkıdır.</p>
      <Table rows={effects} rowKey={row => `${string(row.target)}:${string(row.name)}`} columns={[
        { key: 'target', title: 'İstatistik', cell: row => researchName(row.target) },
        { key: 'name', title: 'Etken', cell: row => label(row.name) },
        { key: 'amount', title: 'Katkı', cell: row => num(row.amount, 5) },
      ]} />
    </details>}
  </Panel>
}

function MatchView({ data, initialForecast }: { data: MatchDetails; initialForecast?: string }) {
  const fixture = object(data.fixture), home = object(fixture.home), away = object(fixture.away)
  const snapshots = rows(data.snapshots)
  const [current, setCurrent] = useState(initialForecast ?? (data.unified?.upcoming ? 'unified' : ''))
  const original = object(data.original)
  const actual = object(data.settled)
  const reported = Array.isArray(data.reported_snapshots) ? data.reported_snapshots : []
  const unified = current === 'unified' ? data.unified : null
  const selected = unified ? undefined : snapshots.find(row => row.record === current) ?? snapshots.find(row => row.record === data.display_record)
  const forecastOptions: [string, string][] = snapshots.map(row => [string(row.record), `${dateTime(row.created_at)}${row.context_experiment ? ' · Takvim deneyi' : ''}${row.record === original.record ? ' · İlk model tahmini' : ''}${reported.includes(row.record) ? ' · Telegram raporu' : ''}`])
  if (data.unified) forecastOptions.unshift(['unified', `${dateTime(data.unified.created_at)} · Birleşik model + StatPal (deneysel)`])
  const measurements = useRemote<ResearchMeasurements>(selected ? endpoint(`${football}/fixtures/${encodeURIComponent(string(data.id))}/research/${encodeURIComponent(string(selected.record))}`) : undefined, 25_000)
  const measured = measurements.data?.outputs.find(output => output.event === 'result')
  const final = actual.score ?? object(fixture.result).regulation ?? fixture.result
  const half = actual.half_time ?? object(fixture.result).half_time
  const observed = { ...object(data.observed_statistics) }
  if (Array.isArray(actual.score) && Array.isArray(actual.half_time)) {
    const [homeGoals, awayGoals] = actual.score, [firstHome, firstAway] = actual.half_time
    if (homeGoals >= firstHome && awayGoals >= firstAway) Object.assign(observed, {
      first_half_goals: firstHome + firstAway, first_half_home_goals: firstHome, first_half_away_goals: firstAway,
      second_half_goals: homeGoals + awayGoals - firstHome - firstAway, second_half_home_goals: homeGoals - firstHome, second_half_away_goals: awayGoals - firstAway,
    })
  }
  return <div className="detail-stack match-detail">
    <header className="match-heading"><div className="match-title"><h3>{string(home.name)} <span>–</span> {string(away.name)}</h3>
      <span>{fixture.competition ? label(fixture.competition) : string(data.competition_name)} · {dateTime(fixture.kickoff)} · TSİ</span></div>
      <div className="match-score">{final ? <><small>Gerçekleşen skor</small><strong>{scoreline(final)}</strong>
        {half ? <small>İlk yarı {scoreline(half)}</small> : null}</> : <Badge value={fixture.status} />}</div></header>
    <Facts items={[[ 'Maç durumu', <Badge value={fixture.status} />],
      ['Sonuç doğrulama', <EvaluationStatus value={actual.forecast ? 'settled' : snapshots.length ? 'pending' : 'unavailable'} />],
      ['Sezon', string(fixture.season)], ['İlk model tahmini', dateTime(actual.forecast_at ?? original.created_at, 'precise')]]} />
    <HistoricalEvaluation data={data} original={original} />
    {forecastOptions.length > 1 && <div className="filters standalone">
      <Select title="Gösterilen maç önü tahmini" value={unified ? 'unified' : selected?.record ?? ''}
        all={!unified && !selected ? 'Kayıt seçin' : undefined} options={forecastOptions} onChange={setCurrent} />
    </div>}
    {unified ? <>
      <Panel title="Birleşik model + StatPal">
        <Facts items={[
          ['Durum', <ModelStatus value="research" />], ['Sürüm', unified.version],
          ['Kaydedildi', dateTime(unified.created_at, 'precise')],
          ['Tahminde kullanılan son veri zamanı', dateTime(unified.cutoff, 'precise')],
        ]} />
      </Panel>
      <ForecastSections key={unified.created_at} data={unified.measurements} observed={observed} />
    </> : selected ? <>
      <Panel title="Kayıtlı model tahmini">
        <Facts items={[
          ['Model', measured?.version ?? modelName(object(selected.adaptive ?? selected.baseline))], ['Kaydedildi', dateTime(selected.created_at, 'precise')],
          ['Tahminde kullanılan son veri zamanı', dateTime(selected.cutoff, 'precise')],
          ['Kayıt denetimi', selected.audited ? 'Geçti' : 'Doğrulanmadı'],
        ]} />
        {Boolean(selected.abstention) && measurements.data?.outputs.length === 0 && <p className="football-note">{missingReason(selected.abstention)}</p>}
      </Panel>
      {selected.calendar_pressure && <CalendarEvidence record={selected} home={string(home.name)} away={string(away.name)} />}
      <RemoteContent key={string(selected.record)} remote={measurements}>{values => <ForecastSections data={values} observed={observed} />}</RemoteContent>
    </> : <Empty text="Bu maç için gösterilebilecek özgün maç önü tahmini bulunamadı." />}
    <FootballDisclosure title="Teknik kanıtlar ve kaynaklar">
      <div className="detail-stack"><Panel title="Kaynak ve gözlenen istatistikler"><Structured value={{ kaynak: fixture.source, ikinci_kaynak: fixture.corroboration,
        alan_kaynakları: fixture.field_sources, istatistikler: data.observed_statistics, doğrulama: data.evidence }} /></Panel>
        {selected && <SnapshotEvidence key={string(selected.record)} record={selected} />}
        <Panel title="İlgili öğrenme kayıtları"><Structured value={data.learning} /></Panel>
      </div>
    </FootballDisclosure>
  </div>
}

export function FootballPage({ detail, close, forecast }: PageProps & { forecast?: string }) {
  const [period, setPeriod] = useState('today')
  const filters = useFilters(`fixtures:${period}`, { direction: period === 'today' ? 'asc' : 'desc' })
  const remote = useRemote<Page & { competitions: RecordData }>(endpoint(`${football}/fixtures`, { ...filters.values, view: period }), 20_000)
  const categories = useRemote<RecordData[]>(endpoint(`${football}/categories`), 60_000)
  const models = useRemote<Page>(endpoint(`${football}/models`, { size: 100 }), 45_000)
  const detailRemote = useRemote<MatchDetails>(detail ? endpoint(`${football}/fixtures/${encodeURIComponent(detail)}`) : undefined, 40_000)
  const columns: Column<RecordData>[] = [
    { key: 'kickoff', title: 'Başlama · TSİ', sortable: true, cell: row => <><b>{row.kickoff ? dateTime(row.kickoff, 'time') : 'Saat eksik'}</b>
      <small className="cell-sub">{dateTime(row.kickoff ?? row.source_date, 'date')}</small></> },
    { key: 'competition', title: 'Organizasyon', sortable: true, cell: row => <>{label(row.competition)}<small className="cell-sub">{string(row.season)}</small></> },
    { key: 'home', title: 'Maç · MS 1/X/2', sortable: true, cell: row => <MatchPreview board={object(row.board)}>
      <LinkRow href={href('football', row.id) + (row.frozen_record ? `&forecast=${encodeURIComponent(string(row.frozen_record))}` : '')}>
        {string(row.home)} – {string(row.away)}
      </LinkRow>
    </MatchPreview> },
    { key: 'research', title: 'Kategori · Tahmin / Gerçek', sortable: true, cell: row => <CategoryPreview board={object(row.board)} /> },
    { key: 'result', title: 'Skor', numeric: true, cell: row => <VerifiedScore board={object(row.board)} /> },
    { key: 'evaluation', title: 'Sonuç doğrulama', sortable: true, cell: row => <VerificationPreview board={object(row.board)} status={row.status} evaluation={row.evaluation} /> },
    { key: 'status', title: 'Maç durumu', sortable: true, cell: row => <Badge value={row.status} /> },
  ]
  return <><PageTitle title="Futbol" detail="Maç takvimi, kayıtlı model tahminleri ve gerçekleşen sonuçlar" actions={<Live asOf={remote.asOf} stale={Boolean(remote.error)} refresh={remote.refresh} />} />
    <Tabs active={period} change={setPeriod} name="Maç dönemi" items={[[ 'today', 'Bugünün maçları'], ['yesterday', 'Dünün maçları'], ['all', 'Tarihsel maçlar']]} />
    <Panel><div className="filters wrap">
      <Search placeholder="Takım veya organizasyon ara" value={filters.values.q} onChange={value => filters.set('q', value)} />
      <Select title="Organizasyon" all="Tümü" value={filters.values.competition} onChange={value => filters.set('competition', value)} options={options(Object.keys(object(remote.data?.competitions)))} />
      <Select title="Maç durumu" all="Tümü" value={filters.values.state} onChange={value => filters.set('state', value)} options={options(['scheduled', 'listed', 'finished', 'postponed', 'cancelled', 'abandoned', 'unknown'])} />
      {period === 'all' && <DateFields values={filters.values} set={filters.set} />}
    </div><details className="advanced-filters"><summary>Araştırma, sezon ve kapsam filtreleri</summary><div className="filters wrap">
      <Search placeholder="Sezon (2026-27)" value={filters.values.season} onChange={value => filters.set('season', value)} />
      <Select title="Model" all="Tümü" options={modelOptions(models.data?.items ?? [])} value={filters.values.model} onChange={value => filters.set('model', value)} />
      <Select title="İstatistik kategorisi" all="Tümü" options={(categories.data ?? []).map(item => [string(item.id), researchName(string(item.id))])} value={filters.values.category} onChange={value => filters.set('category', value)} />
      <Select title="Sonuç doğrulama" all="Tümü" options={[[ 'settled', 'Sonuç doğrulandı'], ['pending', 'Doğrulama bekliyor'],
        ['abstained', 'Tahmin verilmedi'], ['unavailable', 'Değerlendirme yok'], ['quarantined', 'Kaynaklar çelişiyor']]} value={filters.values.evaluation} onChange={value => filters.set('evaluation', value)} />
      <Select title="Veri kapsamı" all="Tümü" options={options(['complete', 'partial', 'missing'])} value={filters.values.completeness} onChange={value => filters.set('completeness', value)} />
      <button className="btn" onClick={filters.reset}>Filtreleri temizle</button>
    </div></details><RemoteContent remote={remote}>{data => <div className="fixtures-grid"><Table rows={data.items} rowKey={rowId} columns={columns} onSort={filters.sort}
      sort={String(filters.values.sort)} direction={String(filters.values.direction)} /><Pagination page={data} change={value => filters.set('page', value)} /></div>}</RemoteContent></Panel>
    {detail && <Drawer title="Maç ayrıntısı" overline="Futbol araştırması" close={close}><RemoteContent remote={detailRemote}>{data => <MatchView key={`${detail}:${forecast}`} data={data} initialForecast={forecast} />}</RemoteContent></Drawer>}
  </>
}

const statpalFields: Record<string, string> = {
  fixtures: 'Maç kaydı', stats: 'Ayrıntılı maç', matched: 'Eşleşen maç', unresolved: 'Eşleşme bekleyen maç',
  regulation: 'Normal süre skoru', half_time: 'İlk yarı skoru', team_stats: 'Takım istatistiği',
  player_stats: 'Oyuncu istatistiği', referee: 'Hakem', referees: 'Hakem', coaches: 'Teknik direktör',
  formations: 'Diziliş', events: 'Maç olayları', standings: 'Puan durumu', availability: 'Eksik oyuncu bildirimi',
  projected_lineups: 'Muhtemel ilk 11', confirmed_lineups: 'Kesin ilk 11', shots: 'Şut',
  shots_on_target: 'İsabetli şut', corners: 'Korner', yellow_cards: 'Sarı kart', red_cards: 'Kırmızı kart',
  fouls: 'Faul', match_xg: 'Maç xG', team: 'Takım profili', player: 'Oyuncu profili', coach: 'Teknik direktör profili',
  sidelined_history: 'Oyuncu eksikliği geçmişi', transfers: 'Transfer geçmişi', attendance: 'Seyirci sayısı',
  weather_values: 'Sayısal hava tahmini', storylines: 'Maç yorumu',
}

const temporalPolicies: Record<string, string> = {
  expanding: 'Tüm geçmiş', rolling_365: 'Son 365 gün', rolling_730: 'Son 730 gün',
  decay_120: '120 gün yarı ömür', decay_365: '365 gün yarı ömür', league_season: 'Lig ve sezon',
  change_detection: 'Dönem değişimi', hierarchical: 'Organizasyonlar arası paylaşım',
}

function StatPalExperiment({ experiment }: { experiment: RecordData }) {
  const metrics = Object.entries(object(experiment.metrics)).flatMap(([id, value]) => {
    const result = object(value), selected = string(result.selected_on_validation), heldout = object(result.heldout)
    return selected ? [{
      id, selected, start: result.heldout_start,
      baseline: object(heldout.expanding), candidate: object(heldout[selected]),
    }] : []
  })
  if (!metrics.length) return <p>Karşılaştırma için yeterli sayıda tarih sıralı örnek yok.</p>
  return <Table rows={metrics} rowKey={row => row.id} columns={[
    { key: 'target', title: 'Ölçüm', cell: row => label(row.id) },
    { key: 'method', title: 'Doğrulamada seçilen yöntem', cell: row => temporalPolicies[row.selected] },
    { key: 'date', title: 'Test başlangıcı', cell: row => dateTime(row.start, 'date') },
    { key: 'n', title: 'Test maçı', cell: row => num(row.candidate.samples), numeric: true },
    { key: 'base', title: 'Tüm geçmiş log kaybı', cell: row => num(row.baseline.log_loss, 4), numeric: true },
    { key: 'loss', title: 'Seçilen yöntem log kaybı', cell: row => num(row.candidate.log_loss, 4), numeric: true },
  ]} />
}

export function CoveragePage({ detail, close }: PageProps) {
  const filters = useFilters('coverage')
  const remote = useRemote<RecordData>(endpoint(`${football}/coverage`, filters.values), 35_000)
  return <><PageTitle title="Veri Merkezi" detail="Maç kapsamı, veri alımı ve kaynak kalitesi" actions={<Live asOf={remote.asOf} stale={Boolean(remote.error)} refresh={remote.refresh} />} />
    <RemoteContent remote={remote}>{data => {
      const canonical = rows(data.canonical), pitch = rows(data.pitch), latest = rows(data.receipts)[0]
      const statpal = object(data.statpal), seconds = numeric(statpal.seconds_left)
      const progress = object(statpal.progress), acquisition = object(statpal.last_acquisition)
      const statpalRows = rows(progress.coverage).filter(row =>
        (!filters.values.competition || row.competition === filters.values.competition)
        && (!filters.values.season || row.season === filters.values.season))
      const totals = object(progress.totals), candidates = rows(progress.candidates)
      const statpalStates: Record<string, string> = {
        ready: 'Veri alımına hazır',
        statpal_trial_unverified: 'Hesap koşulları teyit bekliyor',
        trial_window_closed: 'Veri alımı durdu',
        storage_permission_pending: 'Yazılı saklama izni bekleniyor',
        request_cost_unverified: 'İstek ücreti teyit bekliyor',
      }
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
        {Boolean(statpal.authenticated_at) && <Panel title="StatPal denemesi" subtitle={statpalStates[string(statpal.state)] ?? 'Hesap durumu'}>
          <Facts items={[
            ['Son doğrulanmış erişim', dateTime(statpal.authenticated_at)],
            ['Deneme bitişi', statpal.expires_at ? dateTime(statpal.expires_at) : 'Teyit bekleniyor'],
            ['Yerel veri alımının duracağı an', dateTime(statpal.stop_at)],
            ['Çalışma süresi', seconds === undefined ? '—' : `${Math.floor(seconds / 86400)} gün ${Math.floor(seconds % 86400 / 3600)} saat`],
            ['Bugünkü yerel istek', num(statpal.requests)],
            ['Yerel istek kotası / kalan', `${num(statpal.request_limit)} / ${num(statpal.remaining_requests)}`],
            ['Sağlayıcının son istek sayacı', num(statpal.provider_requests)],
            ['Yerel sayaç yenilenmesi', dateTime(statpal.next_local_quota_reset)],
            ['İndirilen veri (MB)', num((numeric(statpal.wire_bytes) ?? 0) / 1_000_000, 2)],
            ['Yerel veri kotası / kalan (MB)', statpal.bandwidth_limit == null ? '—' : `${num((numeric(statpal.bandwidth_limit) ?? 0) / 1_000_000)} / ${num((numeric(statpal.remaining_wire_bytes) ?? 0) / 1_000_000, 2)}`],
            ['PostgreSQL alanı (MB)', num((numeric(progress.storage_bytes) ?? 0) / 1_000_000, 2)],
            ['Maç listesi ve puan durumu için kalan başlangıç talepleri', num(progress.seed_pending)],
            ['Son alım sonunda hazır bekleyen işler', num(acquisition.pending_ready)],
            ['Kaydedilen veri grubu', num(statpal.stored_batches)],
          ]} />
          <Table rows={statpalRows} rowKey={row => `${row.competition}:${row.season}`} columns={[
            { key: 'c', title: 'Organizasyon', cell: row => label(row.competition) },
            { key: 'y', title: 'Sezon', cell: row => string(row.season) },
            { key: 'listed', title: 'Katalogda', cell: row => row.catalog_fixtures ? 'Maç listesi var' : 'Doğrulanmadı' },
            ...['fixtures', 'matched', 'unresolved', 'stats', 'player_stats', 'referees', 'corners', 'yellow_cards', 'shots', 'confirmed_lineups'].map(key => ({
              key, title: statpalFields[key], cell: (row: RecordData) => num(object(row.counts)[key] ?? 0), numeric: true,
            })),
          ]} />
          <details className="advanced-filters"><summary>Alan kapsamı ve araştırma adayları</summary>
            {Object.keys(totals).length ? <Facts items={Object.entries(totals).map(([key, value]) =>
              [statpalFields[key] ?? label(key), num(value)])} /> : <p>Saklanan lisanslı gözlem henüz yok.</p>}
            {candidates.length > 0 && <Table rows={candidates} rowKey={row => string(row.id)} columns={[
              { key: 'factor', title: 'Araştırma adayı', cell: row => label(row.id) },
              { key: 'support', title: 'Mevcut veri türleri', cell: row => Array.isArray(row.available) ? row.available.map(key => statpalFields[string(key)] ?? label(key)).join(' · ') : '—' },
              { key: 'missing', title: 'Aranan veri türleri', cell: row => Array.isArray(row.required) ? row.required.map(key => statpalFields[string(key)] ?? label(key)).join(' · ') : '—' },
            ]} />}
            {rows(progress.field_samples).length > 0 && <Table rows={rows(progress.field_samples)} rowKey={row => string(row.path)} columns={[
              { key: 'path', title: 'Gözlenen kaynak alanı', cell: row => string(row.path) },
              { key: 'count', title: 'Veri grubu', cell: row => num(row.batches), numeric: true },
            ]} />}
          </details>
        </Panel>}
        {Boolean(statpal.archive_experiment) && <Panel title="Sezonlara göre tarihsel deney" subtitle="Kanonik skorlar ve normal süre PitchAPI verileri">
          <StatPalExperiment experiment={object(statpal.archive_experiment)} />
        </Panel>}
        {Boolean(progress.experiment) && <Panel title="StatPal ile tarihsel deney" subtitle="Eşleşmiş normal süre sonuçları">
          <StatPalExperiment experiment={object(progress.experiment)} />
        </Panel>}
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

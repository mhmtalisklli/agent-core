import { useState, type ReactNode } from 'react'
import { numeric, object, rows, string, type RecordData } from './api'
import { Badge, Empty, Panel, Table, type Column } from './components'
import { dateTime, num, percent, scoreline } from './format'
import { label } from './labels'

const outcomes = ['Ev sahibi', 'Beraberlik', 'Deplasman']
const titles: Record<string, string> = {
  total_goals: 'Toplam gol', home_goals: 'Ev sahibi golleri', away_goals: 'Deplasman golleri',
  both_score: 'İki takımın da gol atması', scoreline: 'Kesin skor dağılımı',
  corners: 'Toplam korner', yellow_cards: 'Sarı kart', red_cards: 'Kırmızı kart',
  shots: 'Toplam şut', shots_on_target: 'Toplam isabetli şut', fouls: 'Toplam faul',
}

function thresholdLevel(event: string) {
  return numeric(/(?:^|_)at_least_(\d+)(?:_goals)?$/.exec(event)?.[1])
}

function eventFamily(event: string) {
  if (thresholdLevel(event) === undefined) return event
  if (event.startsWith('at_least_')) return 'total_goals'
  const prefix = event.split('_at_least_')[0]
  return prefix === 'home' || prefix === 'away' ? `${prefix}_goals` : prefix
}

export function researchName(event: string): string {
  const [period, target] = event.split(':')
  if (target) return `${label(period)} · ${researchName(target)}`
  const level = thresholdLevel(event)
  const family = eventFamily(event)
  const title = titles[family] ?? label(family)
  return level === undefined ? title : `${title} · en az ${level}`
}

export function modelName(model: RecordData) {
  const identity = object(model.identity)
  if (!identity.name) return string(identity.version)
  return `${string(identity.name)}${identity.version && identity.version !== identity.name ? ` · ${identity.version}` : ''}`
}

export function ModelStatus({ value }: { value: unknown }) {
  if (value === 'approved') return <Badge value="approved">Doğrulanmış ve onaylı</Badge>
  if (value === 'research') return <Badge value="research">Deneysel</Badge>
  if (value === 'shadow') return <Badge value="shadow">Deneysel · gölge izleme</Badge>
  if (value === 'reference') return <Badge value="reference">Referans</Badge>
  return <Badge value="unavailable">Kayıt yok</Badge>
}

export function VerdictBadge({ value }: { value: unknown }) {
  if (typeof value !== 'boolean') return <span className="muted-text">—</span>
  return <Badge value={value ? 'succeeded' : 'failed'}>{value ? 'Doğru' : 'Yanlış'}</Badge>
}

export function MetricHelp({ text, children }: { text: string; children: ReactNode }) {
  return <span className="metric-help">{children} <abbr tabIndex={0} title={text} aria-label={text}>ⓘ</abbr></span>
}

export function FootballDisclosure({ title, children }: { title: string; children: ReactNode }) {
  const [open, setOpen] = useState(false)
  return <details className="inline-detail football-disclosure" onToggle={event => setOpen(event.currentTarget.open)}>
    <summary>{title}</summary>{open && children}
  </details>
}

function recordedChance(value: unknown) {
  const amount = numeric(value)
  return amount !== undefined && amount > 0 && amount < 0.0005 ? '<%0,1' : percent(value, true)
}

export function FixtureForecast({ row }: { row: RecordData }) {
  const unified = object(row.unified)
  const experimental = Boolean(unified.researched_at)
  const forecast = experimental ? unified : row
  if (!row.record && !experimental) return <span className="muted-text">Tahmin kaydı yok</span>
  const values = Array.isArray(forecast.probabilities) ? forecast.probabilities : []
  const expected = numeric(forecast.expected_home_goals) !== undefined && numeric(forecast.expected_away_goals) !== undefined
  const counts = object(forecast.count_preview)
  const highlights = [
    ['corners', 'Korner'], ['yellow_cards', 'Sarı kart'], ['red_cards', 'Kırmızı kart'],
    ['shots', 'Şut'], ['shots_on_target', 'İsabetli şut'],
  ]
    .filter(([key]) => numeric(counts[key]) !== undefined)
  return <div className="fixture-forecast">
    {values.length === 3 && <div className="fixture-chances" aria-label="Kayıtlı maç sonucu olasılıkları">
      {outcomes.map((name, index) => <span key={name}>{name} <b>{recordedChance(values[index])}</b></span>)}
    </div>}
    {(expected || numeric(forecast.both_score) !== undefined) && <div className="fixture-forecast-summary">
      {expected && <span>Beklenen gol <b>{num(forecast.expected_home_goals, 2)} – {num(forecast.expected_away_goals, 2)}</b></span>}
      {numeric(forecast.both_score) !== undefined && <span>Karşılıklı gol <b>{recordedChance(forecast.both_score)}</b></span>}
    </div>}
    {highlights.length > 0 && <div className="fixture-forecast-summary" aria-label="Beklenen sayılar">
      {highlights.map(([key, title]) => <span key={key}>{title} <b>{num(counts[key], 2)}</b></span>)}
    </div>}
    {!values.length && !highlights.length && <span className="fixture-finding">{missingReason(row.abstention)}</span>}
    <div className="fixture-model"><ModelStatus value={experimental ? 'research' : values.length ? row.model_status : highlights.length ? 'research' : 'unavailable'} />
      <span title={dateTime(forecast.researched_at, 'precise')}>{experimental ? 'Birleşik model + StatPal' : values.length ? string(row.model) : ''}</span>
      {values.length === 3 && Math.max(...values) < 0.5 && <span title="Üç sonuçtan hiçbiri yüzde elliye ulaşmıyor.">Maç sonucu belirsiz</span>}</div>
  </div>
}

const groups = [
  ['result', 'Maç sonucu dağılımı'], ['goals', 'Goller ve kesin skor'],
  ['first_half', 'İlk yarı'], ['second_half', 'İkinci yarı'], ['corners', 'Kornerler'],
  ['cards', 'Kartlar'], ['shots', 'Şutlar'], ['shots_on_target', 'İsabetli şutlar'], ['other', 'Diğer kayıtlı kategoriler'],
] as const

type History = {
  samples: number | null; scope: 'competition' | 'pooled' | null; population: string | null; reason: string | null;
  log_loss: number | null; mae: number | null; brier: number | null; calibration_error: number | null; accuracy: number | null;
  selection_samples: number | null; calibration_samples: number | null;
}

type ResearchResult = {
  event: string; definition: { family: string; operation: 'count' | 'class' | 'scoreline' | 'threshold'; minimum: number | null };
  lane: 'adaptive' | 'reference' | 'joint' | 'count' | 'candidate' | 'count_reference' | 'candidate_reference';
  version: string; artifact: string | null; status: string;
  probabilities: number[]; origin: string; expected: number | null; interval: [number, number] | null;
  tail_from: number | null; dispersion: number | null; factor_count: number | null; observed_factors: number | null; history: History;
}

type SettlementValue = {
  event: string; lane: string; version: string; artifact: string; state: 'pending' | 'unavailable' | 'settled'; reason: string | null;
  observed: number | null; correct: boolean | null; actual_probability: number | null; error: number | null;
  absolute_error: number | null; squared_error: number | null; log_loss: number | null; brier: number | null;
  interval: [number, number] | null; interval_covered: boolean | null; interval_width: number | null;
}
export type ResearchMeasurements = { outputs: ResearchResult[]; missing: Record<string, string>;
  settlement?: { evaluations: SettlementValue[] } | null }

const sourceNames = { adaptive: 'Çok faktörlü', reference: 'Referans', joint: 'Ortak dağılım', count: 'Sayım modeli',
  candidate: 'Kategori modeli', count_reference: 'Sayım referansı', candidate_reference: 'Kategori referansı' }
const historyReasons: Record<string, string> = {
  no_bound_artifact: 'Bu kayıtla eşleşen değerlendirme bulunamadı.',
  no_event_measurement: 'Bu olay için aynı sürüme bağlı ölçüm yok.',
  empty_holdout: 'Bağımsız tarihsel test örneklemi 0.',
}
const missingReasons: Record<string, string> = {
  no_fitted_target: 'Bu hedef için kayıtlı model eğitilmemiş.',
  not_in_original_snapshot: 'Özgün tahmin bu kategoriyi içermiyor.',
  threshold_not_recorded: 'Bu eşiğe ait olasılık özgün kayıtta yok.',
  category_not_recorded: 'Bu kategori için maç önü sayısal çıktı kaydedilmemiş.',
  invalid_saved_distribution: 'Saklanan dağılım doğrulanamadı.',
  kickoff_unverified: 'Başlama saati doğrulanamadı.',
  preparation_unverified: 'Maç verisinin hazırlığı doğrulanamadı.',
  conflicting_model_evidence: 'Model girdilerindeki kaynaklar çelişiyor.',
  late_run: 'Maç başlangıcından önce tahmin kaydı oluşmadı.',
  insufficient_history: 'Takımların doğrulanmış maç geçmişi yetersiz.',
  cup_regulation_unreviewed: 'Bu organizasyon aşaması için model kapsamı doğrulanmadı.',
  fixture_not_started: 'Maç henüz başlamadı.',
  final_score_pending: 'Doğrulanmış maç sonucu bekleniyor.',
  score_conflict: 'Skor kaynakları uyuşmuyor.',
  canonical_fixture_missing: 'Maçın doğrulanmış eşleşmesi bulunamadı.',
  cancelled: 'Maç iptal edildi.', postponed: 'Maç ertelendi.', abandoned: 'Maç yarıda kaldı.',
  rescheduled: 'Başlama saati özgün kayıttan sonra değişti.',
  regulation_score_unverified: 'Normal süre skoru doğrulanamadı.',
  result_observation_time_unverified: 'Skorun gözlem zamanı doğrulanamadı.',
  halftime_score_pending: 'Doğrulanmış ilk yarı skoru bekleniyor.',
  statistics_pending: 'Tamamlanan maçın ayrıntılı istatistikleri bekleniyor.',
  statistics_scope_unverified: 'İstatistik kaydının maç kapsamı veya zamanı doğrulanamadı.',
  regulation_statistics_unavailable: 'Normal süre istatistiği ayrı doğrulanamadı.',
  statistic_missing: 'Sağlayıcı bu istatistiği henüz vermedi.',
  statistics_disagree: 'Maç toplamı ve iki yarının istatistikleri uyuşmuyor.',
  event_definition_unmapped: 'Bu olayın ölçülebilir karşılığı doğrulanamadı.',
  invalid_forecast_distribution: 'Özgün olasılık dağılımı geçerli değil.',
}
export const missingReason = (reason: unknown) => missingReasons[string(reason)] ?? 'Bu maç için kullanılabilir bir tahmin kaydı yok.'

function groupFor(family: string) {
  if (family === 'result') return 'result'
  if (family.startsWith('first_half')) return 'first_half'
  if (family.startsWith('second_half')) return 'second_half'
  if (['total_goals', 'home_goals', 'away_goals', 'both_score', 'scoreline'].includes(family)) return 'goals'
  if (family.endsWith('corners')) return 'corners'
  if (family.endsWith('cards')) return 'cards'
  if (family.endsWith('shots_on_target')) return 'shots_on_target'
  if (family.endsWith('shots')) return 'shots'
  return 'other'
}

function outcomeName(event: string, index: number, size: number) {
  if (event === 'result') return outcomes[index] ?? '—'
  if (event === 'both_score') return index === 1 ? 'İki takım da gol atar' : 'En az bir takım gol atmaz'
  const minimum = thresholdLevel(event)
  if (minimum !== undefined) return index === 1 ? `En az ${minimum}` : `En çok ${minimum - 1}`
  if (event === 'scoreline') {
    const side = Math.sqrt(size)
    if (Number.isInteger(side) && side > 0) return index < size ? `${Math.floor(index / side)}–${index % side}` : 'Skor aralığı dışında'
  }
  return num(index)
}

function binName(result: ResearchResult, index: number) {
  const { definition, tail_from: tail, probabilities } = result
  if (index === tail) return `${num(tail)} ve üzeri`
  if (definition.operation === 'class' && !['result', 'both_score'].includes(definition.family)) return `Seçenek ${index + 1}`
  if (definition.minimum !== null) return index === 1 ? `En az ${definition.minimum}` : `En çok ${definition.minimum - 1}`
  return outcomeName(definition.family, index, probabilities.length)
}

function uncertainty(result: ResearchResult): string {
  if (result.interval) {
    const [lower, upper] = result.interval.map(value => value === result.tail_from ? `${value}+` : num(value))
    return `%90 dağılım aralığı ${lower}–${upper}`
  }
  const [first, second] = [...result.probabilities].sort((left, right) => right - left)
  return second === undefined ? '—' : `İlk iki olasılık arasındaki fark ${num((first - second) * 100, 1)} puan`
}

function ValidationSummary({ history }: { history: History }) {
  if (!history.samples) return <>
    <span>{historyReasons[history.reason ?? ''] ?? 'Geçmiş ölçüm bulunamadı.'}</span>
    {history.selection_samples !== null && <small>Model seçimi {num(history.selection_samples)} · Kalibrasyon {num(history.calibration_samples)} örnek</small>}
  </>
  const values = [
    history.log_loss !== null && `Log kaybı ${num(history.log_loss, 3)}`,
    history.mae !== null && `Ort. mutlak hata ${num(history.mae, 3)}`,
    history.brier !== null && `Brier ${num(history.brier, 3)}`,
    history.calibration_error !== null && `Kalibrasyon hatası ${percent(history.calibration_error, true)}`,
    history.accuracy !== null && `Doğruluk ${percent(history.accuracy, true)}`,
  ].filter(Boolean)
  const method = history.population === 'independent' ? 'Yeni bağımsız maçlar' : history.population === 'shadow' ? 'Gölge izleme' : 'Ayrılmış tarihsel test'
  return <><span>{method} · {num(history.samples)} maç · {history.scope === 'competition' ? 'Bu organizasyon' : 'Birleşik örneklem'}</span>
    {values.length > 0 && <small>{values.join(' · ')}</small>}</>
}

function ModelProfile({ result }: { result: ResearchResult }) {
  return <div className="model-profile">
    <div><ModelStatus value={result.status} /> <span>{result.version === 'version_unlinked' ? 'Sürüm bağlantısı yok' : result.version}</span></div>
    <div>{result.factor_count === null ? 'Faktör sayısı kaydedilmemiş' : <>{num(result.factor_count)} model faktörü
      {result.observed_factors !== null && ` · Bu maçta gözlenen ${num(result.observed_factors)}`}</>}</div>
    <div className="model-validation"><ValidationSummary history={result.history} /></div>
  </div>
}

function DistributionTable({ result }: { result: ResearchResult }) {
  const indices = result.probabilities.map((_, index) => index)
  const ranked = [...indices].sort((left, right) => result.probabilities[right] - result.probabilities[left])
  const chosen = result.definition.operation === 'scoreline' ? ranked.slice(0, 6)
    : result.definition.operation === 'count' ? ranked.filter(index => result.probabilities[index] > 0).slice(0, 6).sort((left, right) => left - right) : indices.slice(0, 6)
  const rest = indices.filter(index => !chosen.includes(index))
  const table = (items: number[]) => <Table rows={items} rowKey={String} columns={[
    { key: 'event', title: 'Sonuç', cell: index => binName(result, index) },
    { key: 'p', title: 'Model olasılığı', numeric: true, cell: index => <span className="football-probability">
      <meter min={0} max={1} value={result.probabilities[index]} aria-hidden="true" /><b>{recordedChance(result.probabilities[index])}</b></span> },
  ]} />
  return <>{table(chosen)}{rest.length > 0 && <FootballDisclosure title={`Kalan ${rest.length} olasılık`}>{table(rest)}</FootballDisclosure>}</>
}

function SettlementDetail({ result, value }: { result: ResearchResult; value: SettlementValue }) {
  if (value.state !== 'settled') return <div className="target-summary"><Badge value={value.state}>{value.state === 'pending' ? 'Bekliyor' : 'Değerlendirilemedi'}</Badge>
    <span>{missingReason(value.reason)}</span></div>
  return <div className="target-summary settlement-result">
    <Badge value="settled">Sonuç doğrulandı</Badge>
    {value.observed !== null && <strong>Gerçekleşen {result.definition.operation === 'count' ? num(value.observed) : binName(result, value.observed)}</strong>}
    {value.correct !== null && <VerdictBadge value={value.correct} />}
    {value.absolute_error !== null && <span title="Tahmin eksi gerçekleşen. Mutlak hata farkın büyüklüğüdür.">Fark {num(value.error, 2)} · Mutlak hata {num(value.absolute_error, 2)}</span>}
    {value.interval_covered !== null && <span>{value.interval_covered ? 'Aralık içinde' : 'Aralık dışında'}{value.interval_width !== null && ` · Genişlik ${num(value.interval_width)}`}</span>}
    {value.actual_probability !== null && <span>Gerçekleşene verilen olasılık {recordedChance(value.actual_probability)}</span>}
    {value.log_loss !== null && <span title="Daha düşük değer, gerçekleşen sonuca daha yüksek olasılık verildiğini gösterir.">Log kaybı {num(value.log_loss, 3)}</span>}
    {value.brier !== null && <span>Brier {num(value.brier, 3)}</span>}
  </div>
}

function TargetResult({ event, results, actual, evaluated }: { event: string; results: ResearchResult[]; actual: unknown; evaluated: SettlementValue[] }) {
  const result = results[0]
  const settlement = (model: ResearchResult) => evaluated.find(row => row.lane === model.lane &&
    (model.artifact ? row.artifact === model.artifact : row.version === model.version))
  const primary = settlement(result)
  const others = results.slice(1).filter(row => row.lane !== 'joint' || row.version !== result.version ||
    row.probabilities.length !== result.probabilities.length || row.probabilities.some((value, index) => value !== result.probabilities[index]))
  const title = event.includes(':') ? researchName(event.split(':')[1]) : researchName(event)
  const { probabilities, expected } = result
  const best = probabilities.indexOf(Math.max(...probabilities))
  const { minimum } = result.definition
  const calculation = result.origin === 'stored_count_parameters' ?
    `Kayıtlı ortalama ve dağılım parametrelerinden · ${(result.dispersion ?? 0) <= 1e-8 ? 'Poisson' : 'Negatif binom'}` : 'Kayıtlı olasılıklar'
  return <section className="distribution-block research-target" data-target={event}>
    <h3>{title}</h3>
    <div className="target-summary">
      <strong>{expected !== null ? `Beklenen değer ${num(expected, 2)}` : minimum !== null
        ? `En az ${minimum} ${recordedChance(probabilities[1])}` : `${binName(result, best)} ${recordedChance(probabilities[best])}`}</strong>
      <span title="Modelin kendi dağılımındaki belirsizlik.">{uncertainty(result)}</span>
      {!primary && numeric(actual) !== undefined && <span>Gözlenen {num(actual)}</span>}
    </div>
    {primary && <SettlementDetail result={result} value={primary} />}
    <ModelProfile result={result} />
    <small className="distribution-caption">{calculation}</small>
    <DistributionTable result={result} />
    {others.length > 0 && <FootballDisclosure title="Diğer model sonuçları ve karşılaştırma">{others.map((other, index) =>
      <div className="distribution-block target-comparator" key={`${other.lane}:${other.version}:${index}`}>
        <h3>{sourceNames[other.lane]}</h3>
        {other.expected !== null && <p className="target-summary">Beklenen değer {num(other.expected, 2)} · {uncertainty(other)}</p>}
        {settlement(other) && <SettlementDetail result={other} value={settlement(other)!} />}
        <ModelProfile result={other} /><DistributionTable result={other} />
      </div>)}</FootballDisclosure>}
  </section>
}

const leadTargets: Record<string, string[]> = {
  first_half: ['first_half_goals'], second_half: ['second_half_goals'], corners: ['corners'],
  cards: ['yellow_cards', 'red_cards'], shots: ['shots'], shots_on_target: ['shots_on_target'],
}
const targetOrder = ['result', 'total_goals', 'home_goals', 'away_goals', 'both_score', 'scoreline']

function targetRank(event: string) {
  const position = targetOrder.indexOf(event)
  return position >= 0 ? position : targetOrder.length
}

function ForecastGroup({ title, defaultOpen, caption, status, children }: {
  title: string; defaultOpen: boolean; caption: string; status: string; children: ReactNode;
}) {
  const [open, setOpen] = useState(defaultOpen)
  return <details className="forecast-section" open={open} onToggle={event => setOpen(event.currentTarget.open)}>
    <summary><span>{title}{caption && <small>{caption}</small>}</span>
      <span className="forecast-states"><ModelStatus value={status} /></span></summary>
    {open && <div className="forecast-section-body">{children}</div>}
  </details>
}

export function ForecastSections({ data, observed }: { data: ResearchMeasurements; observed: RecordData }) {
  const indexed = new Map<string, ResearchResult[]>()
  const settled = new Map<string, SettlementValue[]>()
  for (const value of data.settlement?.evaluations ?? []) {
    const values = settled.get(value.event)
    if (values) values.push(value)
    else settled.set(value.event, [value])
  }
  for (const result of data.outputs) {
    const event = indexed.get(result.event)
    if (event) event.push(result)
    else indexed.set(result.event, [result])
  }
  return <div className="forecast-sections">{groups.map(([group, title]) => {
    const targets = [...indexed.entries()].filter(([event, results]) => groupFor(event.includes(':') ? event.split(':')[0] : results[0].definition.family) === group)
      .sort(([left], [right]) => targetRank(left) - targetRank(right))
    const missing = Object.entries(data.missing).filter(([event]) => groupFor(eventFamily(event)) === group)
    const [estimates, thresholds] = [false, true].map(isThreshold => targets.filter(([, results]) => (results[0].definition.operation === 'threshold') === isThreshold))
    const main = (leadTargets[group] ?? []).map(event => indexed.get(event)?.[0]).filter(result => result !== undefined)
    const caption = main.filter(result => result.expected !== null).map(result => `${researchName(result.event)} ${num(result.expected, 2)}`).join(' · ')
    const missingList = <Table rows={missing} rowKey={([event]) => event} columns={[
      { key: 'category', title: 'Kategori', cell: ([event]) => researchName(event) },
      { key: 'reason', title: 'Kayıt durumu', cell: ([, reason]) => missingReason(reason) },
    ]} />
    return <ForecastGroup key={group} title={title} defaultOpen={group === 'result'} caption={caption}
      status={main[0]?.status ?? targets[0]?.[1][0].status ?? 'unavailable'}>
      {estimates.map(([event, results]) => <TargetResult key={event} event={event} results={results} actual={observed[event]} evaluated={settled.get(event) ?? []} />)}
      {thresholds.length > 0 && <FootballDisclosure title={`Kayıtlı eşik olasılıkları (${thresholds.length})`}>
        {thresholds.map(([event, results]) => <TargetResult key={event} event={event} results={results} actual={undefined} evaluated={settled.get(event) ?? []} />)}
      </FootballDisclosure>}
      {missing.length > 0 && (targets.length > 0
        ? <FootballDisclosure title={`Kayıt bulunmayan kategoriler (${missing.length})`}>{missingList}</FootballDisclosure> : missingList)}
      {targets.length === 0 && missing.length === 0 && <Empty text="Bu maçın seçili kaydında bu kategoriye ait tahmin yok." />}
    </ForecastGroup>
  })}</div>
}

const errorHelp = 'Modelin gerçekleşen sonuca verdiği olasılığı ölçer. Daha düşük değer, gerçekleşen sonuca daha yüksek olasılık verildiğini gösterir.'

export function HistoricalEvaluation({ data, original }: { data: RecordData; original: RecordData }) {
  const actual = object(data.settled)
  if (!actual.forecast) return null
  const evaluations = rows(data.evaluations)
  const result = evaluations.find(row => row.event === 'result')
  const models = [
    { key: 'reference', name: 'Referans', model: object(original.baseline), verdict: object(result?.reference) },
    { key: 'adaptive', name: 'Çok faktörlü', model: object(original.adaptive), verdict: object(result?.adaptive) },
  ].filter(row => Object.keys(row.verdict).length > 0)
  const columns: Column<RecordData>[] = [
    { key: 'event', title: 'Ölçüm', cell: row => researchName(string(row.event)) },
    { key: 'actual', title: 'Gerçekleşen', cell: row => row.event === 'scoreline' ? scoreline(actual.score) : outcomeName(string(row.event), Number(row.actual), 0) },
    ...models.map(({ key, name }) => ({ key, title: <MetricHelp text={errorHelp}>{name} log kaybı</MetricHelp>, numeric: true,
      cell: (row: RecordData) => <>{num(object(row[key]).loss, 4)} <VerdictBadge value={object(row[key]).correct} /></> })),
  ]
  return <Panel title="İlk model tahmini ve gerçekleşen sonuç" subtitle={`${dateTime(actual.forecast_at, 'precise')} · Doğrulanan skor ${scoreline(actual.score)}`}>
    {models.length ? <Table rows={models} rowKey={row => row.key} columns={[
      { key: 'model', title: 'Özgün model', cell: row => <><b>{row.name}</b><small className="cell-sub">{modelName(row.model)}</small></> },
      { key: 'call', title: 'En olası sonuç', cell: row => outcomeName('result', Number(row.verdict.predicted), 3) },
      { key: 'actual', title: 'Sonuca verdiği olasılık', numeric: true, cell: row => recordedChance(row.verdict.actual_probability) },
      { key: 'correct', title: 'Değerlendirme', cell: row => <VerdictBadge value={row.verdict.correct} /> },
      { key: 'loss', title: <MetricHelp text={errorHelp}>Log kaybı</MetricHelp>, numeric: true, cell: row => num(row.verdict.loss, 4) },
    ]} /> : <Empty text="Sonuç kaydına bağlı ilk tahminin olasılıkları kullanılabilir değil." />}
    {models.length === 1 && <p className="football-note">İlk kayıtta ikinci bir model olmadığı için karşılaştırma tek model üzerinden gösteriliyor.</p>}
    {evaluations.length > 1 && <FootballDisclosure title="Gol, skor ve diğer olayların değerlendirmesi"><Table rows={evaluations} columns={columns} rowKey={row => string(row.event)} /></FootballDisclosure>}
  </Panel>
}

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
  shots: 'Toplam şut', shots_on_target: 'Toplam isabetli şut',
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

export function researchName(event: string) {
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
  if (!row.record) return <span className="muted-text">Tahmin kaydı yok</span>
  const values = Array.isArray(row.probabilities) ? row.probabilities : []
  const expected = numeric(row.expected_home_goals) !== undefined && numeric(row.expected_away_goals) !== undefined
  return <div className="fixture-forecast">
    {values.length === 3 && <div className="fixture-chances" aria-label="Kayıtlı maç sonucu olasılıkları">
      {outcomes.map((name, index) => <span key={name}>{name} <b>{recordedChance(values[index])}</b></span>)}
    </div>}
    {(expected || numeric(row.both_score) !== undefined) && <div className="fixture-forecast-summary">
      {expected && <span>Beklenen gol <b>{num(row.expected_home_goals, 2)} – {num(row.expected_away_goals, 2)}</b></span>}
      {numeric(row.both_score) !== undefined && <span>Karşılıklı gol <b>{recordedChance(row.both_score)}</b></span>}
    </div>}
    {row.conclusion_text ? <span className="fixture-finding">{string(row.conclusion_text)} {numeric(row.conclusion_probability) !== undefined && recordedChance(row.conclusion_probability)}</span>
      : row.abstention ? <span className="fixture-finding">Model tahmin vermedi</span>
      : row.conclusion_reason === 'no_category_meets_reliability' && <span className="fixture-finding">Güvenilir bir sonuç seçmek için kanıt yetersiz</span>}
    <div className="fixture-model"><ModelStatus value={row.model_status} /><span title={dateTime(row.researched_at, 'precise')}>{string(row.model)}</span></div>
  </div>
}

const groups = [
  ['result', 'Maç sonucu dağılımı'], ['goals', 'Goller ve kesin skor'],
  ['first_half', 'İlk yarı'], ['second_half', 'İkinci yarı'], ['corners', 'Kornerler'],
  ['cards', 'Kartlar'], ['shots', 'Şutlar'], ['shots_on_target', 'İsabetli şutlar'], ['other', 'Diğer kayıtlı kategoriler'],
] as const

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

// The labels refer to the saved distribution's outcome indices.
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

const seriesNames = { adaptive: 'Çok faktörlü', baseline: 'Referans', experimental: 'Faktör deneyi' }
const distributionOrder = ['result', 'total_goals', 'home_goals', 'away_goals', 'both_score', 'scoreline']
type Source = keyof typeof seriesNames
type Series = { source: Source; values: RecordData; definitions: RecordData }
type Threshold = { id: string; title: string; values: Partial<Record<Source, number>> }

function storedValues(value: unknown): number[] {
  return Array.isArray(value) && value.length && value.every(item => typeof item === 'number' && item >= 0 && item <= 1) ? value : []
}

function seriesFor(event: string, sources: Series[]) {
  const available = sources.flatMap(({ source, values }) => {
    const distribution = storedValues(values[event])
    return distribution.length ? [{ source, distribution }] : []
  })
  const adaptive = available.find(item => item.source === 'adaptive')?.distribution
  return available.filter(({ source, distribution }) => source !== 'experimental' || !adaptive ||
    distribution.length !== adaptive.length || distribution.some((value, index) => value !== adaptive[index]))
}

function Distribution({ event, sources, title }: { event: string; sources: Series[]; title: string }) {
  const available = seriesFor(event, sources)
  const longest = Math.max(...available.map(item => item.distribution.length), 0)
  if (!longest) return null
  const indices = Array.from({ length: longest }, (_, index) => index)
  const primary = available[0].distribution
  const order = event === 'scoreline' ? indices.sort((left, right) => (primary[right] ?? 0) - (primary[left] ?? 0)) : indices
  const render = (items: number[]) => <Table rows={items} rowKey={String} columns={[
    { key: 'event', title: 'Sonuç', cell: index => outcomeName(event, index, longest) },
    ...available.map(({ source, distribution }) => ({ key: source, title: seriesNames[source], numeric: true,
      cell: (index: number) => <span className="football-probability">{distribution[index] !== undefined && <meter min={0} max={1} value={distribution[index]} aria-hidden="true" />}
        <b>{recordedChance(distribution[index])}</b></span> })),
  ]} />
  return <section className="distribution-block"><h3>{title}</h3>{render(order.slice(0, 6))}
    {order.length > 6 && <FootballDisclosure title={`Kalan ${order.length - 6} olasılık`}>{render(order.slice(6))}</FootballDisclosure>}</section>
}

function Thresholds({ entries }: { entries: Threshold[] }) {
  if (!entries.length) return null
  const sources = (Object.keys(seriesNames) as Source[]).filter(source => entries.some(entry => entry.values[source] !== undefined))
  return <FootballDisclosure title={`Kayıtlı eşik olasılıkları (${entries.length})`}><Table rows={entries} rowKey={row => row.id} columns={[
    { key: 'event', title: 'Eşik', cell: row => row.title },
    ...sources.map(source => ({ key: source, title: seriesNames[source], numeric: true, cell: (row: Threshold) => recordedChance(row.values[source]) })),
  ]} /></FootballDisclosure>
}

function countRows(families: string[], review: RecordData, counts: RecordData[], observed: RecordData) {
  return families.flatMap(family => {
    const details = object(review[family])
    const original = counts.filter(row => row.category === family).map(row => ({
      key: `${family}:${row.candidate}`, family, estimate: row.mean, reference: row.baseline,
      status: row.active === true ? 'approved' : 'shadow', model: row.candidate, actual: observed[family],
    }))
    if (numeric(details.research_mean) !== undefined) original.unshift({
      key: family, family, estimate: details.research_mean, reference: details.reference_mean,
      status: 'research', model: details.model, actual: observed[family],
    })
    return original
  })
}

function storedThresholds(events: string[], sources: Series[], families: string[], review: RecordData): Threshold[] {
  const entries = new Map<string, Threshold>()
  const add = (family: string, level: number, source: Source, value: number) => {
    const id = `${family}:${level}`
    const row = entries.get(id) ?? { id, title: `${researchName(family)} · en az ${level}`, values: {} }
    row.values[source] = value
    entries.set(id, row)
  }
  for (const event of events) {
    for (const { source, definitions, values } of sources) {
      const definition = object(definitions[event])
      const minimum = numeric(definition.minimum) ?? thresholdLevel(event)
      const distribution = storedValues(values[event])
      if (minimum !== undefined && distribution.length === 2) add(string(definition.family, eventFamily(event)), minimum, source, distribution[1])
    }
  }
  for (const family of families) {
    for (const [level, probability] of Object.entries(object(object(review[family]).thresholds_at_least))) {
      const minimum = numeric(level), value = numeric(probability)
      if (minimum !== undefined && value !== undefined) add(family, minimum, 'experimental', value)
    }
  }
  return [...entries.values()]
}

export function ForecastSections({ record, categories, observed }: { record: RecordData; categories: RecordData[]; observed: RecordData }) {
  const baseline = object(record.baseline), adaptive = object(record.adaptive), review = object(record.category_reviews)
  const periods = object(record.period_probabilities), counts = rows(record.count_forecasts)
  const registry = new Map(categories.map(row => [string(row.id), string(row.family, eventFamily(string(row.id)))]))
  const sources: Series[] = [
    { source: 'adaptive', values: object(adaptive.probabilities), definitions: object(adaptive.definitions) },
    { source: 'baseline', values: object(baseline.probabilities), definitions: object(baseline.definitions) },
    { source: 'experimental', values: object(record.joint_goals), definitions: {} },
  ]
  const fullEvents = [...new Set(sources.flatMap(source => Object.keys(source.values)))]
  const familyOf = (event: string) => string(object(sources.find(source => source.definitions[event])?.definitions[event]).family,
    registry.get(event) ?? eventFamily(event))
  const families = [...new Set([...registry.values(), ...Object.keys(review).map(familyOf), ...counts.map(row => string(row.category)), ...Object.keys(observed)])]
  const sideOrder = (family: string) => family.split('_').includes('away') ? 2 : family.split('_').includes('home') ? 1 : 0
  const eventOrder = (event: string) => distributionOrder.indexOf(event) < 0 ? distributionOrder.length : distributionOrder.indexOf(event)

  return <div className="forecast-sections">{groups.map(([group, title]) => {
    const groupFamilies = families.filter(family => groupFor(family) === group)
      .sort((left, right) => sideOrder(left) - sideOrder(right))
    const events = fullEvents.filter(event => groupFor(familyOf(event)) === group)
    const estimates = countRows(groupFamilies, review, counts, observed)
    const thresholds = storedThresholds(events, sources, groupFamilies, review)
    const periodSources: Series[] = [{ source: 'experimental', values: object(periods[group]), definitions: {} }]
    const periodEvents = Object.keys(periodSources[0].values)
    const distributions = events.filter(event => thresholdLevel(event) === undefined &&
      !sources.some(source => object(source.definitions[event]).operation === 'threshold') && seriesFor(event, sources).length > 0)
      .sort((left, right) => eventOrder(left) - eventOrder(right))
    const hasOutput = Boolean(distributions.length || periodEvents.length || estimates.length || thresholds.length)
    const insufficient = groupFamilies.some(family => object(review[family]).validation === 'abstention')
    const observedOnly = groupFamilies.filter(family => numeric(observed[family]) !== undefined && !estimates.some(row => row.family === family))
    const headline = group === 'goals' ? undefined : estimates.find(row => row.family === group) ?? estimates[0]
    const states = new Set([
      ...estimates.map(row => row.status),
      ...sources.filter(source => events.some(event => storedValues(source.values[event]).length)).map(source =>
        source.source === 'adaptive' ? string(adaptive.status, 'research') : source.source === 'baseline' ? 'reference' : 'research'),
      ...(periodEvents.length ? ['research'] : []),
    ])
    return <details key={group} className="forecast-section" open={group === 'result' ? true : undefined}>
      <summary><span>{title}{headline && <small>{researchName(headline.family)} ortalaması {num(headline.estimate, 2)}</small>}</span>
        <span className="forecast-states">{hasOutput ? [...states].map(state => <ModelStatus key={state} value={state} />)
          : insufficient ? <Badge value="pending">Veri yetersiz</Badge> : <Badge value="unknown">Tahmin yok</Badge>}</span></summary>
      <div className="forecast-section-body">
        {distributions.map(event => <Distribution key={event} event={event} sources={sources} title={event === 'result' ? 'Ev sahibi, beraberlik ve deplasman' : researchName(event)} />)}
        {periodEvents.map(event => <Distribution key={`${group}:${event}`} event={event} sources={periodSources} title={researchName(event)} />)}
        {estimates.length > 0 && <Table rows={estimates} rowKey={row => row.key} columns={[
          { key: 'category', title: 'Ölçüm', cell: row => <span title={string(row.model)}>{researchName(row.family)}</span> },
          { key: 'mean', title: 'Model ortalaması', numeric: true, cell: row => num(row.estimate, 2) },
          { key: 'reference', title: 'Referans ortalaması', numeric: true, cell: row => num(row.reference, 2) },
          { key: 'actual', title: 'Gerçekleşen', numeric: true, cell: row => num(row.actual) },
          { key: 'status', title: 'Durum', cell: row => <ModelStatus value={row.status} /> },
        ]} />}
        <Thresholds entries={thresholds} />
        {observedOnly.length > 0 && <Table rows={observedOnly} rowKey={String} columns={[
          { key: 'event', title: 'Gözlenen istatistik', cell: researchName },
          { key: 'actual', title: 'Gerçekleşen', numeric: true, cell: family => num(observed[family]) },
        ]} />}
        {!hasOutput && <Empty text="Bu maçın seçili kaydında bu kategoriye ait model tahmini bulunmuyor." />}
      </div>
    </details>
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

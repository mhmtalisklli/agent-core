import { ArrowRight, BrainCircuit, FlaskConical, GitBranch, Layers3, ListChecks } from 'lucide-react'
import { useState } from 'react'
import { endpoint, numeric, object, rows, string, type Page, type RecordData, useRemote } from './api'
import { LineChart } from './charts'
import { Badge, DateFields, Drawer, Empty, Facts, LinkRow, Live, PageTitle, Pagination, Panel, recordPage,
  RemoteContent, Search, Select, Stat, Structured, Table, Tabs, useFilters, type Column } from './components'
import { dateTime, localDay, num, percent, short } from './format'
import { factorExplanation, factorSearchTerms, label } from './labels'
import type { PageProps } from './corePages'
import { MetricHelp, missingReason, researchName, VerdictBadge } from './footballForecasts'

const football = '/football'
const href = (page: string, detail: unknown) => `#${page}?detail=${encodeURIComponent(string(detail, ''))}`
const rowId = (row: RecordData, i: number) => string(row.id ?? row.key, String(i))
const options = (ids: string[]): [string, string][] => ids.map(id => [id, label(id)])
const modelOptions = (items: RecordData[]) => items.map(row => [string(row.key), `${label(row.version)} · ${short(row.key, 26)}`] as [string, string])
const interval = (value: unknown) => Array.isArray(value) && value.length === 2 ? `${num(value[0], 5)} – ${num(value[1], 5)}` : '—'

function FactorHeatmap({ view, items }: { view: RecordData; items: RecordData[] }) {
  const targets = Object.entries(object(view.heatmap))
  if (!targets.length || !items.length) return <Empty text="Bu sürüm için karşılaştırılabilir faktör ölçümü yok." />
  return <div className="table-scroll heat-scroll"><table className="heatmap"><thead><tr><th scope="col">Faktör grubu</th>
    {targets.map(([key]) => <th scope="col" key={key} title={label(key)}><span>{label(key)}</span></th>)}</tr></thead>
    <tbody>{items.map(row => <tr key={string(row.id)}><th scope="row"><LinkRow href={href('factors', row.id)}>{label(row.id)}</LinkRow></th>
      {targets.map(([target, active]) => {
        const used = Array.isArray(active) && active.includes(row.id)
        return <td key={target} title={`${label(target)} · ${used ? 'Kullanıldı' : 'Kullanım kaydı yok'}`}><span className={used ? 'heat used' : 'heat'} aria-label={used ? 'Kullanıldı' : 'Kullanım kaydı yok'} /></td>
      })}</tr>)}</tbody></table></div>
}

function FactorView({ data }: { data: RecordData }) {
  const factor = object(data.factor), measurement = object(object(data.measurements)[string(data.target)])
  const columns = object(measurement.columns), uncertainty = object(measurement.uncertainty)
  const history = rows(data.history).slice().reverse()
  const [selected, setSelected] = useState('')
  const knownColumns = [...new Set(history.flatMap(item => Object.keys(object(object(item.measurement).columns))))]
  const column = knownColumns.includes(selected) ? selected : knownColumns[0]
  const points = history.flatMap(item => {
    const value = numeric(object(object(object(item.measurement).columns)[column]).standardized_coefficient)
    return value === undefined ? [] : [{ label: dateTime(item.created_at, 'time'), value }]
  })
  const effects = history.flatMap(item => {
    const value = numeric(object(object(item.measurement).uncertainty).neutralization_loss_delta)
    return value === undefined ? [] : [{ label: dateTime(item.created_at, 'time'), value }]
  })
  return <><p className="intro">{factorExplanation(string(factor.id), factor.definition)}</p><Facts items={[
    ['Faktör kimliği', <code>{string(factor.id)}</code>], ['Kaynak', label(factor.source)], ['Kaynak alanı', string(factor.field)],
    ['Uygulanabilir hedef', string(factor.applicability)], ['Veri kalitesi', label(measurement.data_quality)],
    ['Eksik veri yöntemi', label(measurement.missing_treatment)], ['Ölçüm sınırı', string(measurement.limitation)],
  ]} />
  <Panel title="Öğrenilen katsayılar ve eksik gözlemler" subtitle="Katsayılar standartlaştırılmış model ölçeğindedir."><Table rows={Object.entries(columns).map<RecordData>(([id, data]) => ({ id, ...object(data) }))} rowKey={rowId} columns={[
    { key: 'id', title: 'Özellik', cell: row => <code>{string(row.id)}</code> },
    { key: 'obs', title: 'Gözlem', cell: row => num(row.historical_observations), numeric: true },
    { key: 'miss', title: 'Eksik', cell: row => num(row.missing_observations), numeric: true },
    { key: 'coef', title: 'Katsayı', cell: row => num(row.standardized_coefficient, 6), numeric: true },
    { key: 'mcoef', title: 'Eksiklik etkisi', cell: row => num(row.missing_coefficient, 6), numeric: true },
    { key: 'stumps', title: 'Doğrusal olmayan bölme', cell: row => Array.isArray(row.boosted_splits) ? num(row.boosted_splits.length) : '—', numeric: true },
  ]} /></Panel>
  <Panel title="Ölçülen katkı ve belirsizlik"><Facts items={[
    ['Nötrleştirme sonrası log kaybı farkı', num(uncertainty.neutralization_loss_delta, 6)],
    ['Eşleştirilmiş haftalık güven aralığı', interval(uncertainty.paired_week_interval)], ['Örnek türü', label(uncertainty.sample_kind)],
    ['Örnek sayısı', num(uncertainty.n)], ['Karar', label(uncertainty.decision)],
  ]} /><Structured value={{ organizasyonlar: uncertainty.by_competition, etkileşimler: measurement.interactions }} /></Panel>
  <Panel title="Katsayı geçmişi" subtitle="Aynı sayısal özellik için saklanmış model sürümleri">
    {knownColumns.length > 0 && <div className="filters"><Select title="Özellik" value={column} options={knownColumns.map(key => [key, key])} onChange={setSelected} /></div>}
    <div className="chart-pad"><LineChart points={points} name="Özellik katsayısının sürümlere göre değişimi" /></div>
  </Panel>
  <Panel title="Model katkısı geçmişi" subtitle="Nötrleştirme sonrası log kaybı farkı"><div className="chart-pad"><LineChart points={effects} name="Faktör katkısı geçmişi" /></div>
    <Table rows={history.slice().reverse()} rowKey={rowId} columns={[
      { key: 'revision', title: 'Sürüm', cell: row => <LinkRow href={href('models', `factor-challenger:${string(row.dataset)}`)}>{string(row.version)} · {short(row.dataset, 8)}</LinkRow> },
      { key: 'at', title: 'Zaman', cell: row => dateTime(row.created_at) },
      { key: 'loss', title: 'Log kaybı farkı', numeric: true, cell: row => num(object(object(row.measurement).uncertainty).neutralization_loss_delta, 5) },
    ]} /></Panel>
  <Panel title="Doğrusal olmayan model ve sütun kanıtı"><Structured value={columns} /></Panel></>
}

export function FactorsPage({ detail, close, initialModel }: PageProps & { initialModel?: string }) {
  const filters = useFilters('factors', { target: 'home_goals', model: initialModel, size: 25 })
  const [tab, setTab] = useState('table')
  const scope = useRemote<RecordData>(endpoint(`${football}/fixtures`, { size: 1 }), 0)
  const modelList = useRemote<Page>(endpoint(`${football}/models`, { size: 100 }), 50_000)
  const data = useRemote<RecordData>(endpoint(`${football}/factors`, { ...filters.values,
    q: factorSearchTerms(String(filters.values.q ?? '')), size: tab === 'heat' ? 100 : filters.values.size, page: tab === 'heat' ? 1 : filters.values.page,
  }), 45_000)
  const selected = useRemote<RecordData>(detail ? endpoint(`${football}/factors/${encodeURIComponent(detail)}`, {
    target: filters.values.target, model: filters.values.model,
  }) : undefined, 45_000)
  const columns: Column<RecordData>[] = [
    { key: 'id', title: 'Faktör', sortable: true, cell: row => <><LinkRow href={href('factors', row.id)}>{label(row.id)}</LinkRow><small className="cell-sub">{factorExplanation(string(row.id), row.definition)}</small></> },
    { key: 'origin', title: 'Köken', cell: row => label(row.origin) },
    { key: 'use', title: 'Kullanım', cell: row => <Badge value={row.consumed ? 'healthy' : row.available ? 'observed' : row.available === false ? 'missing' : 'unknown'}>{row.consumed ? 'Modelde' : row.available ? 'Mevcut' : row.available === false ? 'Eksik' : 'Bilinmiyor'}</Badge> },
    { key: 'features', title: 'Özellik', sortable: true, cell: row => num(row.learned_columns), numeric: true },
    { key: 'observed', title: 'En geniş gözlem', sortable: true, cell: row => num(row.observed), numeric: true },
    { key: 'missing', title: 'En az eksik', sortable: true, cell: row => num(row.missing), numeric: true },
    { key: 'loss_delta', title: filters.values.competition ? 'Lig kaybı farkı' : 'Log kaybı farkı', sortable: !filters.values.competition,
      cell: row => num(filters.values.competition ? object(row.competition_effect).loss_delta : row.loss_delta, 6), numeric: true },
    { key: 'interval', title: 'Güven aralığı', cell: row => interval(row.interval) },
  ]
  return <><PageTitle title="Faktörler" detail="Gerçek model girdileri, öğrenilen etkiler ve veri kapsamı" actions={<Live asOf={data.asOf} stale={Boolean(data.error)} refresh={data.refresh} />} />
    <RemoteContent remote={data}>{record => {
      const registry = object(record.registry), targets = object(record.targets), current = object(targets[string(record.target)])
      const page = recordPage(object(record.page))
      return <div className="dashboard-stack"><div className="stat-grid">
        <Stat name="Kayıtlı faktör" value={num(registry.total)} icon={<Layers3 size={20} />} detail={`${num(registry.human)} uzman tanımlı · ${num(registry.autonomous)} otonom`} />
        <Stat name="Kullanılabilir grup" value={num(current.available_groups)} icon={<ListChecks size={20} />} color="green" detail={label(record.target)} />
        <Stat name="Modelin kullandığı grup" value={num(current.consumed_groups)} icon={<BrainCircuit size={20} />} color="violet" detail={label(record.target)} />
        <Stat name="Sayısal özellik" value={num(current.numeric_columns)} icon={<GitBranch size={20} />} color="amber" detail={label(record.target)} />
      </div><Panel><div className="filters wrap">
        <Search placeholder="Faktör veya kaynak ara" value={filters.values.q} onChange={value => filters.set('q', value)} />
        <Select title="Hedef" value={filters.values.target} options={options(Object.keys(targets))} onChange={value => filters.set('target', value)} />
        <Select title="Model sürümü" all="Güncel model" value={filters.values.model} options={modelOptions((modelList.data?.items ?? []).filter(row => row.matrix))} onChange={value => filters.set('model', value)} />
        <Select title="Ölçüm organizasyonu" all="Birleşik ölçüm" value={filters.values.competition} options={options(Object.keys(object(scope.data?.competitions)))} onChange={value => filters.set('competition', value)} />
        <Select title="Faktör durumu" all="Tümü" value={filters.values.state} options={options(['consumed', 'available', 'missing', 'human', 'autonomous'])} onChange={value => filters.set('state', value)} />
      </div><Tabs name="Faktör görünümü" active={tab} change={setTab} items={[[ 'table', 'Faktör tablosu'], ['heat', 'Kategori ısı haritası']]} />
      {tab === 'heat' ? <><p className="panel-note"><span className="heat used" /> Modelde kullanıldı <span className="heat" /> Kullanım kaydı yok</p>
        <FactorHeatmap view={record} items={page.items} /></> : <>
        <Table rows={page.items} columns={columns} rowKey={rowId} onSort={filters.sort} sort={String(filters.values.sort)} direction={String(filters.values.direction)} />
        <Pagination page={page} change={value => filters.set('page', value)} />
      </>}</Panel></div>
    }}</RemoteContent>
    {detail && <Drawer title={label(detail)} overline="Faktör ayrıntısı" close={close}><RemoteContent remote={selected}>{record => <FactorView key={`${detail}:${String(record.matrix)}`} data={record} />}</RemoteContent></Drawer>}
  </>
}

export function DiscoveryPage({ detail, close }: PageProps) {
  const filters = useFilters('discoveries')
  const remote = useRemote<RecordData>(endpoint(`${football}/discoveries`, filters.values), 25_000)
  const targets = useRemote<RecordData[]>(endpoint(`${football}/categories`), 80_000)
  const [study, candidate] = detail?.split('|') ?? []
  const selected = useRemote<RecordData>(study && candidate ? endpoint(`${football}/discoveries/${encodeURIComponent(study)}/${encodeURIComponent(candidate)}`) : undefined)
  const columns: Column<RecordData>[] = [
    { key: 'definition', title: 'Hipotez', sortable: true, cell: row => <LinkRow href={href('discovery', `${row.study}|${row.candidate}`)}>{string(row.definition)}</LinkRow> },
    { key: 'target', title: 'Hedef', sortable: true, cell: row => label(row.target) },
    { key: 'state', title: 'Karar', sortable: true, cell: row => <><Badge value={row.state} />{Boolean(row.reexamined) && <small className="cell-sub">Yeniden sınandı</small>}</> },
    { key: 'at', title: 'Keşif zamanı', sortable: true, cell: row => dateTime(row.at) },
    { key: 'training_rows', title: 'Eğitim örneği', numeric: true, cell: row => num(row.training_rows) },
    { key: 'coefficient', title: 'Katsayı', numeric: true, cell: row => num(row.coefficient, 6) },
  ]
  return <><PageTitle title="Faktör Keşifleri" detail="Hipotezler, tarihsel deneyler ve bağımsız incelemeler" actions={<Live asOf={remote.asOf} stale={Boolean(remote.error)} refresh={remote.refresh} />} />
    <RemoteContent remote={remote}>{data => {
      const runs = rows(data.studies), states = object(data.states), queue = object(data.queue), page = recordPage(data)
      return <div className="dashboard-stack"><div className="stat-grid">
        <Stat name="Keşif çalışması" value={num(runs.length)} icon={<FlaskConical size={20} />} detail={`Son çalışma ${dateTime(runs[0]?.created_at, 'time')}`} />
        <Stat name="Sınanan hipotez" value={num(runs.reduce((sum, row) => sum + (numeric(row.evaluated) ?? 0), 0))} icon={<BrainCircuit size={20} />} color="violet" detail={`${num(states.rejected ?? 0)} reddedildi · seçilen filtre`} />
        <Stat name="Yeni faktör kaydı" value={num(runs.reduce((sum, row) => sum + (numeric(row.registered) ?? 0), 0))} icon={<Layers3 size={20} />} color="green" detail="Keşif çalışmalarında" />
        <Stat name="Uzman inceleme kuyruğu" value={num((numeric(queue.pending) ?? 0) + (numeric(queue.leased) ?? 0))} icon={<ListChecks size={20} />} color="amber" detail={`${num(queue.leased ?? 0)} çalışıyor · ${num(queue.completed ?? 0)} tamamlandı`} />
      </div><Panel title="Hipotez kayıtları"><div className="filters wrap"><Search placeholder="Hipotez veya hedef ara" value={filters.values.q} onChange={value => filters.set('q', value)} />
        <Select title="Karar" all="Tümü" value={filters.values.state} options={options(['supported', 'registered', 'uncertain', 'rejected', 'insufficient_validation_support', 'insufficient_training_support', 'screened_only', 'reexamined'])} onChange={value => filters.set('state', value)} />
        <Select title="Hedef" all="Tümü" value={filters.values.target} options={options((targets.data ?? []).map(row => string(row.id)))} onChange={value => filters.set('target', value)} />
        <Select title="Keşif çalışması" all="Tümü" value={filters.values.study} options={runs.map(row => [string(row.key), dateTime(row.created_at)])} onChange={value => filters.set('study', value)} />
      </div><Table rows={page.items} columns={columns} rowKey={(row, i) => `${row.study}:${row.candidate}:${i}`} onSort={filters.sort} sort={String(filters.values.sort)} direction={String(filters.values.direction)} />
        <Pagination page={page} change={value => filters.set('page', value)} /></Panel>
        <Panel title="Keşif ve kayıt geçmişi"><Table rows={runs} rowKey={rowId} columns={[
          { key: 'at', title: 'Zaman', cell: row => <LinkRow onClick={() => filters.set('study', string(row.key))}>{dateTime(row.created_at)}</LinkRow> },
          { key: 'fixtures', title: 'Arşiv maçları', cell: row => num(row.fixtures), numeric: true },
          { key: 'evaluated', title: 'Tam sınanan', cell: row => num(row.evaluated), numeric: true },
          { key: 'screened', title: 'Ön taranan', cell: row => num(row.screened), numeric: true },
          { key: 'registered', title: 'Yeni kayıt', cell: row => num(row.registered), numeric: true },
        ]} /></Panel>
      </div>
    }}</RemoteContent>
    {detail && <Drawer title="Hipotez ayrıntısı" overline="Faktör keşfi" close={close}><RemoteContent remote={selected}>{data => {
      const experiment = object(data.experiment), calculation = object(experiment.calculation)
      return <><p className="intro">{string(experiment.definition)}</p><Facts items={[
        ['Oluşturuldu', dateTime(data.at)], ['Hedef', label(experiment.target)], ['Köken', label(experiment.origin)],
        ['Karar', <Badge value={experiment.decision ?? experiment.status} />], ['Öğrenilen katsayı', num(experiment.coefficient, 6)],
        ['Eğitim örneği', num(experiment.training_rows)], ['Güven aralığı', interval(experiment.week_interval)], ['Düzeltilmiş p değeri', num(experiment.adjusted_p, 5)],
      ]} /><Panel title="Formül ve dayanak"><Structured value={{ formül: calculation, kaynaklar: experiment.required_sources, organizasyonlar: experiment.applicable_competitions, zaman_kuralı: experiment.availability_rule }} /></Panel>
        <Panel title="Doğrulama ve kalibrasyon"><Structured value={{ doğrulama: experiment.validation, kalibrasyon: experiment.calibration, eğitim_kayıp_farkı: experiment.training_loss_delta, karar: experiment.decision }} /></Panel>
        <Panel title="Uzman incelemeleri ve sonraki uygunluk"><Structured value={{ işler: data.jobs, incelemeler: data.reviews }} /></Panel>
        {typeof data.artifact === 'string' && <LinkRow href={href('models', data.artifact)}>İncelenen model kaydı <ArrowRight size={15} /></LinkRow>}
      </>
    }}</RemoteContent></Drawer>}
  </>
}

function MetricTable({ entries, prospective = false }: { entries: RecordData[]; prospective?: boolean }) {
  return <Table rows={entries} rowKey={(row, i) => `${row.model}:${row.competition}:${i}`} columns={[
    { key: 'model', title: 'Model', cell: row => row.model === 'reference' ? 'Referans' : label(row.model) },
    ...(prospective ? [{ key: 'competition', title: 'Organizasyon', cell: (row: RecordData) => label(row.competition) }] : []),
    { key: 'count', title: 'Örnek', cell: row => num(row.count), numeric: true },
    { key: 'accuracy', title: 'Doğruluk', cell: row => percent(row.accuracy, true), numeric: true },
    { key: 'balanced', title: 'Dengeli doğruluk', cell: row => percent(row.balanced_accuracy, true), numeric: true },
    { key: 'loss', title: 'Log kaybı', cell: row => num(row.log_loss, 4), numeric: true },
    { key: 'brier', title: 'Brier', cell: row => num(row.brier, 4), numeric: true },
    { key: 'ece', title: 'Kalibrasyon hatası', cell: row => num(row.ece, 4), numeric: true },
    { key: 'confidence', title: 'Doğruluk aralığı', cell: row => interval(row.accuracy_interval) },
  ]} />
}

function eventScores(event: unknown): RecordData[] {
  return Object.entries(object(event)).filter(([, row]) => numeric(object(row).count) !== undefined)
    .map(([model, row]) => ({ model, ...object(row) }))
}

function ModelView({ data }: { data: RecordData }) {
  const model = object(data.identity), provenance = object(data.provenance), history = object(data.historical), clean = object(data.independent)
  const [selected, setSelected] = useState('result')
  const metrics = eventScores(history[selected]), independent = eventScores(clean[selected])
  const pairs = metrics.flatMap(row => numeric(row.log_loss) === undefined ? [] : [{ label: label(row.model), value: numeric(row.log_loss)! }])
  return <><Facts items={[[ 'Model', string(model.version ?? model.name)], ['Özellik şeması', string(model.feature_schema)],
    ['Eğitim zamanı', dateTime(model.trained_at)], ['Eğitim kesimi', dateTime(model.data_cutoff)], ['Arşiv maçı', num(data.fixtures)],
    ['Yöntem', label(data.method)], ['Kalibrasyon', Object.values(object(provenance.calibration)).map(v => label(v)).join(' · ') || '—'],
  ]} />
  {typeof data.matrix === 'string' && <a className="row-link related-links" href={`#factors?model=${encodeURIComponent(data.matrix)}`}>Bu sürümün faktör matrisini aç <ArrowRight size={15} /></a>}
  <Panel title="Örneklem ve bilgi kesimi"><Structured value={provenance.population ?? data.candidate ?? data.groups} /></Panel>
  <Panel title="Aynı örneklemde tarihsel kıyas" subtitle="Kullanılan tarihsel test seti, bağımsız ileri örneklemden ayrı gösterilir.">
    {Object.keys(history).length > 0 && <div className="filters"><Select title="Olay" value={selected} options={options(Object.keys(history).filter(key => !key.includes(':')))} onChange={setSelected} /></div>}
    <MetricTable entries={metrics} />{pairs.length > 0 && <div className="chart-pad"><LineChart points={pairs} name="Aynı popülasyonda log kaybı karşılaştırması" /></div>}
  </Panel>
  <Panel title="Bağımsız değerlendirme"><MetricTable entries={independent} /></Panel>
  <Panel title="Özellik kapsamı ve hiperparametreler"><Structured value={{ hedefler: data.targets, parametreler: data.parameters, sayım_deneyleri: data.count_targets, yarılar: data.half_outcomes, gölge_kayıtları: data.performance }} /></Panel></>
}

export function ModelsPage({ detail, close }: PageProps) {
  const filters = useFilters('models')
  const remote = useRemote<Page>(endpoint(`${football}/models`, filters.values), 40_000)
  const selected = useRemote<RecordData>(detail ? endpoint(`${football}/models/${encodeURIComponent(detail)}`) : undefined, 45_000)
  const columns: Column<RecordData>[] = [
    { key: 'version', title: 'Model', sortable: true, cell: row => <><LinkRow href={href('models', row.key)}>{label(row.version)}</LinkRow><small className="cell-sub mono">{short(row.key, 31)}</small></> },
    { key: 'state', title: 'Durum', sortable: true, cell: row => <Badge value={row.state} /> },
    { key: 'schema', title: 'Özellik şeması', cell: row => string(row.schema) },
    { key: 'trained_at', title: 'Eğitim zamanı', cell: row => dateTime(row.trained_at ?? row.created_at) },
    { key: 'cutoff', title: 'Veri kesimi', cell: row => dateTime(row.cutoff) },
    { key: 'features', title: 'En çok özellik', sortable: true, cell: row => num(row.features), numeric: true },
    { key: 'sample', title: 'Arşiv maçı', cell: row => num(row.fixtures), numeric: true },
  ]
  return <><PageTitle title="Modeller" detail="Referans, deneysel ve kategoriye özel model sürümleri" actions={<Live asOf={remote.asOf} stale={Boolean(remote.error)} refresh={remote.refresh} />} />
    <Panel><div className="filters"><Search placeholder="Model sürümü veya kimliği ara" value={filters.values.q} onChange={value => filters.set('q', value)} /><a className="subtle-link" href="#performance?view=categories">Kategori araştırmaları <ArrowRight size={15} /></a></div>
      <RemoteContent remote={remote}>{data => <><Table rows={data.items} columns={columns} rowKey={row => string(row.key)} onSort={filters.sort} sort={String(filters.values.sort)} direction={String(filters.values.direction)} />
        <Pagination page={data} change={value => filters.set('page', value)} /></>}</RemoteContent>
    </Panel>
    {detail && <Drawer title="Model ayrıntısı" overline={short(detail, 33)} close={close}><RemoteContent remote={selected}>{data => <ModelView key={detail} data={data} />}</RemoteContent></Drawer>}
  </>
}

function Categories({ items }: { items: RecordData[] }) {
  const [search, setSearch] = useState('')
  const [selected, setSelected] = useState('')
  const shown = items.filter(row => `${label(row.id)} ${row.id}`.toLocaleLowerCase('tr').includes(search.toLocaleLowerCase('tr')))
  const item = items.find(row => row.id === selected)
  return <><Panel><div className="filters"><Search placeholder="Olay veya kategori ara" value={search} onChange={setSearch} /></div>
    <Table rows={shown} columns={[
      { key: 'id', title: 'Olay veya kategori', cell: row => <LinkRow onClick={() => setSelected(string(row.id))}>{label(row.id)}</LinkRow> },
      { key: 'state', title: 'Durum', cell: row => <Badge value={row.state} /> },
      { key: 'model', title: 'Model', cell: row => string(row.model) },
      { key: 'features', title: 'Özellik', cell: row => num(row.numeric_columns), numeric: true },
      { key: 'groups', title: 'Faktör', cell: row => num(row.consumed_groups), numeric: true },
      { key: 'seen', title: 'Eğitim gözlemi', cell: row => num(object(row.count).train), numeric: true },
    ]} rowKey={rowId} />
  </Panel>{item && <Drawer title={label(item.id)} overline="Kategori araştırması" close={() => setSelected('')}>
    <Facts items={[[ 'Durum', <Badge value={item.state} />], ['Model', string(item.model)], ['Özellik', num(item.numeric_columns)], ['Faktör', num(item.consumed_groups)]]} />
    {item.state === 'unavailable' && <Empty text="Bu kategori için etkin model veya doğrulanmış değerlendirme bulunamadı." />}
    <Panel title="Tarihsel model ölçümü"><MetricTable entries={eventScores(item.historical)} /></Panel>
    <Panel title="Bağımsız ölçüm"><MetricTable entries={eventScores(item.independent)} /></Panel>
    <Panel title="Örneklem, eşik ve kategori deneyleri"><Structured value={{ eşikler: item.thresholds, değerlendirme: item.count }} /></Panel>
    <a className="row-link" href={`#performance?category=${encodeURIComponent(string(item.id))}`}>İleriye dönük performans <ArrowRight size={15} /></a>
  </Drawer>}</>
}

function setPeriod(value: string): [string, string] {
  const date = localDay()
  return ({ today: [date, date], yesterday: [localDay(1), localDay(1)], week: [localDay(6), date],
    month: [localDay(29), date], current: [`${date.slice(0, 7)}-01`, date], all: ['', ''], custom: ['', ''],
  } as Record<string, [string, string]>)[value] ?? ['', '']
}

function SettlementMetrics({ entries, league = false }: { entries: RecordData[]; league?: boolean }) {
  const count = entries.some(row => row.operation === 'count')
  const columns: Column<RecordData>[] = [
    { key: 'model', title: 'Model sürümü', cell: row => <>{string(row.version)}<small className="cell-sub">{row.lane === 'reference' ? 'Referans' : short(row.model, 28)}</small></> },
    ...(league ? [{ key: 'company', title: 'Organizasyon', cell: (row: RecordData) => label(row.competition) }] : []),
    { key: 'n', title: 'Ölçülen / bekleyen / eksik', cell: row => `${num(row.count)} / ${num(row.pending)} / ${num(row.unavailable)}` },
    ...(count ? [
      { key: 'mae', title: 'Mutlak hata', numeric: true, cell: (row: RecordData) => num(row.mae, 3) },
      { key: 'rmse', title: <MetricHelp text="Kareli hataların ortalamasının karekökü, büyük hatalara daha fazla ağırlık verir.">Kareli hata kökü</MetricHelp>, numeric: true, cell: (row: RecordData) => num(row.rmse, 3) },
      { key: 'bias', title: 'Ortalama fark', numeric: true, cell: (row: RecordData) => num(row.bias, 3) },
      { key: 'interval', title: 'Gerçekleşen / hedef kapsama', cell: (row: RecordData) => `${percent(row.interval_coverage, true)} / ${percent(row.interval_nominal, true)}` },
      { key: 'width', title: 'Ort. aralık genişliği', numeric: true, cell: (row: RecordData) => num(row.interval_width, 2) },
    ] : [
      { key: 'hits', title: 'Doğru / yanlış', cell: (row: RecordData) => `${num(row.correct)} / ${num(row.incorrect)}` },
      { key: 'accuracy', title: 'Doğruluk', numeric: true, cell: (row: RecordData) => percent(row.accuracy, true) },
      { key: 'brier', title: 'Brier', numeric: true, cell: (row: RecordData) => num(row.brier, 4) },
      { key: 'calibration', title: 'Kalibrasyon hatası', numeric: true, cell: (row: RecordData) => percent(row.ece, true) },
    ]),
    { key: 'loss', title: 'Log kaybı', numeric: true, cell: row => num(row.log_loss, 4) },
  ]
  return <Table rows={entries} columns={columns} rowKey={row => `${row.model}:${row.competition ?? ''}`} />
}

function CountComparison({ entries }: { entries: RecordData[] }) {
  const comparison = (value: unknown) => {
    const row = object(value)
    return numeric(row.mae) !== undefined ? `Mutlak hata ${num(row.mae, 3)} · Log kaybı ${num(row.log_loss, 3)}`
      : `${percent(row.accuracy, true)} doğru · Log kaybı ${num(row.log_loss, 3)}`
  }
  return <Table rows={entries} rowKey={row => string(row.model)} columns={[
    { key: 'model', title: 'Araştırma modeli', cell: row => string(row.version) },
    { key: 'fixtures', title: 'Aynı maç sayısı', numeric: true, cell: row => num(row.fixtures) },
    { key: 'adaptive', title: 'Araştırma ölçümü', cell: row => comparison(row.adaptive) },
    { key: 'reference', title: 'Referans ölçümü', cell: row => comparison(row.reference) },
  ]} />
}

const learningLabels: Record<string, string> = {
  own_goals: 'Kendi kalesine goller',
  shot_definition_and_team_total: 'Şut tanımı ve takım toplamları',
  competition_partial_pooling: 'Organizasyonun kendi ortalaması',
  opponent_adjusted_intensity: 'Rakibe göre hücum yoğunluğu',
  score_state_pressure_and_player_participation: 'Skor durumu, baskı ve oyuncu katılımı',
  count_dispersion: 'Sayım dağılımındaki değişkenlik',
  regulation_disciplinary_counts: 'Normal sürede kart sayımı',
  referee_team_and_player_discipline: 'Hakem, takım ve oyuncu disiplini',
  rare_event_excess_zero: 'Nadir olaylarda sıfır sıklığı',
  discipline_tail_calibration: 'Nadir kart sonuçlarının kalibrasyonu',
  goal_distribution_and_team_strength: 'Gol dağılımı ve takım gücü',
  recency: 'Yakın tarihli sonuçların etkisi',
  pregame_form: 'Maç öncesi form',
  last_audited_research_model: 'Son denetlenmiş günlük araştırma sürümü',
  independent_prospective_evidence_and_review_required: 'Bağımsız maç öncesi ölçüm ve inceleme bekleniyor',
  pooled_poisson: 'Ortak Poisson',
  historical_context: 'Tarihsel bağlam',
  competition_poisson: 'Organizasyona özel Poisson',
  shrunk_competition_poisson: 'Kısmen ortak Poisson',
  shrunk_competition_nb: 'Kısmen ortak negatif binom',
  red_card_zero_mixture: 'Sıfır ağırlıklı kırmızı kart modeli',
  reference: 'Referans',
  rejected: 'Testte geride kaldı',
  supported: 'Tarihsel test destekledi',
  uncertain: 'Belirsiz',
}

const lifecycleFamilies: Record<string, string> = {
  goals: 'Maç sonucu, goller ve devreler', corners: 'Kornerler', shots: 'Şutlar ve isabetli şutlar',
  yellow_cards: 'Sarı kartlar', red_cards: 'Kırmızı kartlar', fouls: 'Fauller',
}

function CalendarLearning({ data }: { data: RecordData }) {
  const research = object(data.study)
  const families = Object.entries(object(data.families)).map<RecordData>(([id, row]) => ({ id, ...object(row) }))
  const ablation = Object.entries(object(research.ablation)).map<RecordData>(([id, row]) => ({ id, ...object(row) }))
  const decisions = rows(data.decisions).map(row => ({ ...row, ...object(row.evaluation) }))
  const coefficients = Object.entries(object(research.coefficients)).flatMap(([target, list]) =>
    rows(list).map<RecordData>(entry => ({ ...entry, target })))
  const reasons: Record<string, string> = {
    insufficient_independent_population: 'Bağımsız maç ve tarih sayısı yetersiz',
    insufficient_matched_coverage: 'Aynı maçlarda yeterli doğrulanmış sonuç yok',
    insufficient_competition_stability: 'Farklı liglerde yeterli örnek yok',
    paired_practical_improvement_not_established: 'Ölçülebilir iyileşme doğrulanmadı',
    ongoing_data_rights_and_regulation_labels_unverified: 'Kalıcı kullanım izni veya maç istatistiği doğrulaması eksik',
    emergency_promotion_stop: 'Otomatik seçim sahip tarafından durduruldu',
    independent_results_pending: 'Bağımsız maç sonuçları bekleniyor',
    no_eligible_candidate: 'Uygun aday kaydı yok',
    paired_prospective_validation_passed: 'İleriye dönük doğrulama tamamlandı',
    critical_input_coverage_lost: 'Gerekli veri kapsamı düştü',
    no_eligible_durable_input: 'Güncel kalıcı lisanslı fikstür kapsamı eksik',
  }
  const reasonLabel = (reason: unknown) => reasons[string(reason)] ?? label(reason)
  return <Panel title="Fikstür yükü ve otomatik model seçimi">
    <p className="quiet">{data.paused ? 'Otomatik etkinleştirme duraklatıldı.' : 'Otomatik etkinleştirme açık. Adaylar yalnız bağımsız doğrulamadan sonra kullanıma alınır.'}</p>
    <Table rows={families} rowKey={rowId} columns={[
      { key: 'family', title: 'Kategori', cell: row => lifecycleFamilies[string(row.id)] },
      { key: 'active', title: 'Kullanılan model', cell: row => row.active ? short(object(row.active).artifact, 30) : 'Mevcut günlük model' },
      { key: 'previous', title: 'Geri dönüş modeli', cell: row => row.previous ? short(object(row.previous).artifact, 30) : 'Mevcut günlük model' },
      { key: 'candidate', title: 'Aday', cell: row => row.candidate ? <>{short(object(object(row.candidate).model).artifact, 30)}<small className="cell-sub">{dateTime(object(row.candidate).due)} değerlendirme</small></> : '—' },
      { key: 'frozen', title: 'Maç öncesi kayıt', cell: row => <>{num(row.frozen)} <small className="cell-sub">{num(row.eligible_frozen)} terfi ölçümüne uygun</small></> },
      { key: 'reason', title: 'Durum', cell: row => reasonLabel(row.reason) },
    ]} />
    <details className="inline-detail"><summary>Arşiv deneyi ve öğrenilen katsayılar</summary>
      <Facts items={[[ 'Eğitim', num(research.train)], ['Tarihsel sınama', num(research.holdout)], ['Adayın eğitim kapsamı', num(research.prospective_fit)],
        ['Son eğitim günü', dateTime(research.prospective_fit_through)], ['Aday ağırlık kaydı', short(research.weights, 24)]]} />
      <Table rows={ablation} rowKey={rowId} columns={[
        { key: 'id', title: 'Kategori', cell: row => researchName(string(row.id)) },
        { key: 'count', title: 'Aynı maç', cell: row => num(object(row.candidate).count) },
        { key: 'before', title: 'Takvim etkisi olmadan', cell: row => num(object(row.champion).log_loss, 4) },
        { key: 'after', title: 'Takvim etkisiyle', cell: row => num(object(row.candidate).log_loss, 4) },
        { key: 'uncertainty', title: 'Farkın güven aralığı', cell: row => interval(row.interval) },
      ]} />
      <Table rows={coefficients} rowKey={(row, i) => string(row.target) + i} columns={[
        { key: 'target', title: 'Hedef', cell: row => researchName(string(row.target)) },
        { key: 'feature', title: 'Etken', cell: row => label(row.feature) },
        { key: 'coefficient', title: 'Katsayı', cell: row => num(row.coefficient, 5) },
        { key: 'uncertainty', title: '%95 belirsizlik aralığı', cell: row => interval(row.jackknife_95_interval) },
      ]} />
    </details>
    <details className="inline-detail"><summary>Bağımsız ölçümler, terfi ve geri alma geçmişi</summary>
      <Table rows={decisions} rowKey={(row, i) => string(row.cohort, String(i))} columns={[
        { key: 'status', title: 'Karar', cell: row => label(row.status) },
        { key: 'paired', title: 'Eşlenik maç / farklı tarih', cell: row => `${num(row.paired)} / ${num(row.dates)}` },
        { key: 'loss', title: 'Hata farkı', cell: row => num(row.family_delta, 4) },
        { key: 'interval', title: 'Aralık', cell: row => interval(row.interval) },
        { key: 'reason', title: 'Gerekçe', cell: row => Array.isArray(row.reasons) ? row.reasons.map(reasonLabel).join(' · ') : '—' },
      ]} />
      <Table rows={rows(data.history)} rowKey={(row, i) => `${string(row.family)}:${num(row.sequence ?? i)}`} columns={[
        { key: 'at', title: 'Zaman', cell: row => dateTime(row.at) },
        { key: 'family', title: 'Kategori', cell: row => lifecycleFamilies[string(row.family)] },
        { key: 'action', title: 'İşlem', cell: row => ({ activated: 'Etkinleşti', suspended: 'Askıya alındı', rolled_back: 'Geri alındı' })[string(row.action)] ?? '—' },
        { key: 'before', title: 'Önceki', cell: row => short(object(row.previous).artifact, 24) },
        { key: 'after', title: 'Yeni', cell: row => short(object(row.current).artifact, 24) },
        { key: 'reason', title: 'Gerekçe', cell: row => reasonLabel(row.reason) },
      ]} />
    </details>
  </Panel>
}

function Learning({ data }: { data: RecordData }) {
  const windowNames: Record<string, string> = { train: 'Eğitim', selection: 'Model seçimi',
    calibration: 'Kalibrasyon', held_out: 'Tarihsel sınama', unseen_to_parent: 'Her iki model için yeni',
    unseen_after_legacy: 'İlk kayıtta görülmemiş', wide_archive: 'Geniş arşiv' }
  const summary = object(data.daily_summary)
  const historical = object(summary.calibration_diagnostic)
  const comparisons = object(historical.scores)
  const [category, setCategory] = useState('result')
  const cards = rows(data.category_scorecards)
  const targets = [...new Set(cards.map(row => string(row.event)))]
  const shown = cards.filter(row => row.event === category)
  return <div className="dashboard-stack">
    {Boolean(data.context_lifecycle) && <CalendarLearning data={object(data.context_lifecycle)} />}
    <Panel title="Gerçek tahmin hatalarından öğrenme"><Facts items={[
      ['İncelenen tahmin kaydı', num(data.analyses)],
      ['İncelemesi tamamlanan görev', num(data.completed)],
      ['İnceleme bekleyen görev', num(data.pending)],
    ]} /></Panel>
    <Panel title="Son 24 saatte öğrenme"><Facts items={[
      ['Değerlendirilen maç', num(summary.evaluated)],
      ['Arşivden kurtarılan maç', num(summary.recovered)],
      ['Ölçüm üreten tarihsel deney', num(summary.historical_measured)],
      ['Adaptif / birleşik / kalibrasyon eğitimi',
        `${num(summary.adaptive_training)} / ${num(summary.unified_training)} / ${num(summary.calibration_training)}`],
      ['Kalibrasyon gölgesi', `${num(summary.shadow_settled)} / ${num(summary.shadow_issued)} sonuçlandı`],
      ['TASK-022 öğretmen harcaması', `${string(summary.paid_task_usd, '0')} USD`],
    ]} />
      {Object.keys(comparisons).length > 0 && <p className="quiet">
        Maç sonucu log loss, tarihsel {num(historical.test)} maçta
        {' '}{num(object(object(comparisons.adaptive).result).log_loss, 4)}
        {' → '}{num(object(object(comparisons.calibrated).result).log_loss, 4)}.
      </p>}
    </Panel>
    {cards.length > 0 && <Panel title="Kayıtlı günlük kategori puanları">
      <Select title="Kategori" value={category} options={targets.map(id => [id, researchName(id)])} onChange={setCategory} />
      <Table rows={shown} rowKey={(row, index) => `${string(row.model)}:${index}`} columns={[
        { key: 'model', title: 'Model', cell: row => <>{string(row.version)}<small className="cell-sub">{label(row.lane)}</small></> },
        { key: 'count', title: 'Değerlendirilen / uygun', cell: row => `${num(object(row.current).count)} / ${num(object(row.current).eligible)}` },
        { key: 'accuracy', title: 'Doğruluk', cell: row => percent(object(row.current).accuracy) },
        { key: 'brier', title: 'Brier', cell: row => num(object(row.current).brier, 4) },
        { key: 'mae', title: 'Ort. mutlak hata', cell: row => num(object(row.current).mae, 3) },
        { key: 'bias', title: 'Yönlü sapma', cell: row => num(object(row.current).bias, 3) },
        { key: 'exceedance', title: 'Beklentiyi aşma', cell: row => percent(object(row.current).expected_exceedance_rate) },
      ]} />
    </Panel>}
    <Panel title="Eğitim geçmişi ve model seçimi"><Table rows={rows(data.models)} rowKey={rowId} columns={[
      { key: 'version', title: 'Sürüm', cell: row => <>{string(row.version)}<small className="cell-sub">{dateTime(row.at)} · {short(row.id, 24)}</small></> },
      { key: 'state', title: 'Kullanım', cell: row => <>{row.state === 'preferred' ? 'Tercih edilen' : 'Deneysel aday'}<small className="cell-sub">{learningLabels[string(row.reason)] ?? 'İnceleme kaydı yok'}</small></> },
      { key: 'windows', title: 'Tarih aralıkları', cell: row => <>{Object.entries(object(row.windows)).map(([key, value]) => {
        const window = object(value)
        return <small className="cell-sub" key={key}>{windowNames[key] ?? label(key)} · {num(window.n)} maç{window.first ? ` · ${window.first} – ${window.last}` : ''}</small>
      })}</> },
      { key: 'latest', title: 'Eğitime giren son maç', cell: row => dateTime(row.latest_training_match) },
      { key: 'result', title: 'Maç sonucu log kaybı', cell: row => {
        const results = object(row.result_comparison)
        return <>{num(object(results.multi_factor).log_loss, 4)}<small className="cell-sub">Aynı aralıkta önceki {num(object(results.parent_adaptive).log_loss, 4)}</small></>
      } },
      { key: 'prospective', title: 'Maç öncesi bağımsız izleme', cell: row => {
        const updates = object(row.prospective)
        return `${num(updates.settled ?? 0)} sonuçlandı · ${num(updates.pending ?? 0)} bekliyor`
      } },
      { key: 'changes', title: 'Model değişiklikleri', cell: row => <details><summary>Katsayı değişimleri</summary>{Object.entries(object(row.changes)).map(([key, value]) => {
        const change = object(value)
        return <small key={key} className="cell-sub">{researchName(key)} · En büyük ortak katsayı farkı {num(change.maximum_common_coefficient_change, 4)}</small>
      })}</details> },
    ]} /></Panel>
    <Panel title="Tahmin, gerçekleşen sonuç ve araştırma deneyi"><Table rows={rows(data.jobs)} rowKey={rowId} columns={[
      { key: 'teams', title: 'Maç', cell: row => <LinkRow href={`${href('football', row.fixture)}&forecast=${encodeURIComponent(string(row.forecast))}`}>{Array.isArray(row.teams) ? row.teams.join(' – ') : 'Maç kaydı'}<small className="cell-sub">{dateTime(row.kickoff)}</small></LinkRow> },
      { key: 'category', title: 'İncelenen olay', cell: row => researchName(string(row.category)) },
      { key: 'measurement', title: 'Tahmin / gerçekleşen / fark', cell: row => `${num(row.expected, 2)} / ${num(row.actual)} / ${num(row.signed_error, 2)}` },
      { key: 'status', title: 'İnceleme', cell: row => <>{row.reviewed ? (row.experiment === 'measured' ? 'Tarihsel deney ölçüldü' : 'Tarihsel etiket yetersiz') : 'Bekliyor'}{row.significant && <small className="cell-sub">Özgün tahminde belirgin sapma</small>}{row.historical_recovery && <small className="cell-sub">Arşivden kurtarılan değerlendirme</small>}</> },
      { key: 'hypotheses', title: 'Hipotez ve bulgular', cell: row => <details><summary>Ayrıntılar</summary>
        {(Array.isArray(row.hypotheses) ? row.hypotheses : []).map(value => <small className="cell-sub" key={string(value)}>{learningLabels[string(value)] ?? label(value)}</small>)}
        {Object.entries(object(row.history)).map(([season, count]) => <small className="cell-sub" key={season}>{season} · {num(count)} etiketli maç</small>)}
        {Object.entries(object(row.outcomes)).filter(([,value]) => object(value).log_loss != null).map(([key,value]) => {
          const metric = object(value)
          return <small className="cell-sub" key={key}>{learningLabels[key] ?? label(key)} · Log kayıp {num(metric.log_loss, 3)} · {learningLabels[string(metric.decision)] ?? 'Ölçüldü'}</small>
        })}
      </details> },
    ]} /></Panel>
  </div>
}

export function PerformancePage({ initialView, initialCategory }: { initialView?: string; initialCategory?: string }) {
  const [tab, setTab] = useState(initialView === 'categories' || initialView === 'learning' ? initialView : 'performance')
  const filters = useFilters('performance', { start: localDay(6), end: localDay(), category: initialCategory ?? 'result' })
  const [period, changePeriod] = useState('week')
  const ledger = useRemote<RecordData>(tab === 'performance' ? endpoint(`${football}/performance`, filters.values) : undefined, 30_000)
  const categories = useRemote<RecordData[]>(endpoint(`${football}/categories`), 60_000)
  const learning = useRemote<RecordData>(tab === 'learning' ? endpoint(`${football}/learning`) : undefined, 35_000)
  const models = useRemote<Page>(endpoint(`${football}/models`, { size: 100 }), 60_000)
  const source = models.data?.items.find(row => row.key === filters.values.model && row.has_history)
    ?? models.data?.items.find(row => row.version === 'multi-factor-adaptive-v4' && row.has_history)
  const historic = useRemote<RecordData>(tab === 'performance' && source ? endpoint(`${football}/models/${encodeURIComponent(string(source.key))}`) : undefined, 60_000)
  const model = String(filters.values.model ?? '')
  const report = filters.values.report
  const eventNames = [...new Set([...(categories.data ?? []).map(item => string(item.id)),
    ...(Array.isArray(ledger.data?.events) ? ledger.data.events.map(item => string(item)) : [])])]
  const reports = rows(ledger.data?.reports).map(row => [string(row.id),
    `${dateTime(row.forecast_at)} · ${Array.isArray(row.fixtures) ? row.fixtures.length : '—'} maç`] as [string, string])
  return <><PageTitle title="Performans" detail="Olay bazında geçmiş ve maç öncesi model sonuçları" actions={<Live asOf={tab === 'learning' ? learning.asOf : ledger.asOf ?? categories.asOf} stale={Boolean(tab === 'learning' ? learning.error : ledger.error ?? categories.error)} refresh={() => { ledger.refresh(); categories.refresh(); historic.refresh(); learning.refresh() }} />} />
    <Tabs active={tab} change={setTab} name="Araştırma görünümü" items={[[ 'performance', 'Performans'], ['categories', 'Kategori araştırmaları'], ['learning', 'Hata incelemesi ve eğitim']]} />
    {tab === 'learning' ? <RemoteContent remote={learning}>{data => <Learning data={data} />}</RemoteContent> : tab === 'categories' ? <RemoteContent remote={categories}>{items => <Categories items={items} />}</RemoteContent> : <div className="dashboard-stack">
      <div className="filters standalone wrap"><Select title="Telegram raporu" all="Tüm kayıtlar" value={report} options={reports} onChange={value => filters.set('report', value)} />
        <Select title="Görünüm" value={filters.values.population ?? 'fixtures'} options={[[ 'fixtures', 'Bağımsız maçlar'], ['snapshots', 'Tahmin kayıtları']]} onChange={value => filters.set('population', value)} />
        {!report && <><Select title="Dönem" value={period} options={[[ 'today', 'Bugün'], ['yesterday', 'Dün'], ['week', 'Son 7 gün'],
        ['month', 'Son 30 gün'], ['current', 'Bu ay'], ['custom', 'Özel dönem'], ['all', 'Tüm zamanlar']]} onChange={value => {
          changePeriod(value)
          const [start, end] = setPeriod(value); filters.set('start', start); filters.set('end', end)
        }} /><DateFields values={filters.values} set={(key, value) => { changePeriod('custom'); filters.set(key, value) }} /></>}
        <Select title="Organizasyon" all="Tümü" value={filters.values.competition} options={options(['eng_pl', 'esp_ll', 'ita_sa', 'deu_bl', 'fra_l1', 'nld_ed', 'prt_pl', 'tur_sl', 'uefa_cl', 'uefa_el'])} onChange={value => filters.set('competition', value)} />
        <Select title="Model" all="Tümü" value={model} options={modelOptions(models.data?.items ?? [])} onChange={value => filters.set('model', value)} />
        <Select title="Olay" value={filters.values.category} options={eventNames.map(key => [key, researchName(key)])} onChange={value => filters.set('category', value)} />
      </div>
      <RemoteContent remote={ledger}>{data => {
        const states = object(data.states), totals = rows(data.totals), breakdown = rows(data.breakdown)
        const series = rows(data.timeline)
        const tracked = model || string(series.find(item => item.model === 'reference')?.model ?? series.find(item => numeric(item.count))?.model)
        const count = totals.some(row => row.operation === 'count')
        const trends = series.filter(item => item.model === tracked).flatMap(item => {
          const n = numeric(count ? item.mae : item.accuracy)
          return n === undefined ? [] : [{ value: count ? n : n * 100, label: string(item.day).slice(5) }]
        })
        const snapshotPage = recordPage(object(data.snapshots))
        const chosen = object(data.selected_report)
        return <><div className="stat-grid">
          <Stat name="Seçili kapsamdaki maç" value={num(data.fixtures)} icon={<Layers3 size={20} />} />
          <Stat name="Kategoride tahmini olan maç" value={num(data.evaluated)} icon={<ListChecks size={20} />} color="violet" />
          <Stat name="Sonucu ölçülen maç" value={num(states.settled ?? 0)} icon={<FlaskConical size={20} />} color="green" />
          <Stat name="Eksik veya bekleyen maç" value={num((numeric(states.pending) ?? 0) + (numeric(states.unavailable) ?? 0))} icon={<BrainCircuit size={20} />} color="amber" detail={`${num(states.pending ?? 0)} bekliyor · ${num(states.unavailable ?? 0)} değerlendirilemedi`} />
        </div>
        {data.population === 'snapshots' && <Panel title="Tahmin kayıtları" subtitle={chosen.forecast_at ? `Telegram kaydı · ${dateTime(chosen.forecast_at, 'precise')}` : researchName(string(data.category))}><Table rows={snapshotPage.items} rowKey={rowId} columns={[
          { key: 'match', title: 'Maç', cell: row => <LinkRow href={`${href('football', row.fixture)}&forecast=${encodeURIComponent(string(row.forecast))}`}>{Array.isArray(row.teams) ? row.teams.join(' – ') : 'Maç kaydı'}</LinkRow> },
          { key: 'version', title: 'Model ve tahmin zamanı', cell: row => <>{string(row.version)}<small className="cell-sub">{dateTime(row.forecast_at, 'precise')}</small></> },
          { key: 'status', title: 'Değerlendirme', cell: row => row.state === 'settled' ? <><Badge value="settled" /> <VerdictBadge value={row.correct} /></> : <><Badge value={row.state} /><small className="cell-sub">{missingReason(row.reason)}</small></> },
          { key: 'values', title: 'Beklenti / gerçekleşen', cell: row => row.operation === 'count' ? `${num(row.expected,2)} / ${num(row.observed)}` : percent(row.actual_probability, true) },
          { key: 'loss', title: 'Hata', numeric: true, cell: row => num(row.absolute_error ?? row.log_loss, 3) },
        ]} /><Pagination page={snapshotPage} change={value => filters.set('page', value)} /></Panel>}
        <Panel title="İleriye dönük performans" subtitle={`${researchName(string(data.category))} · Model ve maç başına tek kayıt`}><SettlementMetrics entries={totals} /></Panel>
        <Panel title="Aynı maçlarda referans ve araştırma modeli"><CountComparison entries={rows(data.paired)} /></Panel>
        <Panel title="Organizasyona göre performans"><SettlementMetrics entries={breakdown} league /></Panel>
        <Panel title={count ? 'Mutlak hata eğilimi' : 'Doğruluk eğilimi'}><div className="chart-pad"><LineChart points={trends} bounds={count ? undefined : [0, 100]} name={count ? 'Günlere göre hata' : 'Günlere göre doğruluk'} /></div></Panel></>
      }}</RemoteContent>
      <Panel title="Tarihsel model kıyası" subtitle="İlk geniş modelin sabit tarihsel kıyas örneklemi"><RemoteContent remote={historic}>{data => <MetricTable entries={eventScores(object(data.historical)[String(filters.values.category)])} />}</RemoteContent></Panel>
    </div>}
  </>
}

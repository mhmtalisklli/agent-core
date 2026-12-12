import { Check, Minus, X } from 'lucide-react'
import type { ReactNode } from 'react'
import { numeric, rows, type RecordData } from './api'
import { MetricHelp } from './footballForecasts'
import { num, percent, scoreline } from './format'

const categories = [
  ['both_score', 'KG Var'],
  ['over_2_5', '2,5 Üst'],
  ['over_3_5', '3,5 Üst'],
  ['corners', 'Korner'],
  ['yellow_cards', 'Sarı Kart'],
] as const

const resultLabels = ['MS 1', 'MS X', 'MS 2']

function outcomeMark(mark: unknown, isCount: boolean) {
  if (mark === 'yes') return isCount ? 'Beklenen sayı aşıldı' : 'Olay gerçekleşti'
  if (mark === 'no') return isCount ? 'Gerçekleşen sayı beklentinin altında' : 'Olay gerçekleşmedi'
  if (mark === 'equal') return 'Gerçekleşen ve beklenen sayı eşit'
  return 'Doğrulanmış karşılaştırma yok'
}

function FixtureMark({ mark, isCount, description }: { mark: unknown; isCount: boolean; description?: string }) {
  const title = description ?? outcomeMark(mark, isCount)
  const icon = mark === 'yes' ? <Check size={13} /> : mark === 'no' ? <X size={13} /> : <Minus size={13} />
  return <span className="fixture-mark" title={title} aria-label={title}
    role="img" data-mark={typeof mark === 'string' ? mark : 'unavailable'}>{icon}</span>
}

export function MatchPreview({ board, children }: { board: RecordData; children: ReactNode }) {
  const chances = Array.isArray(board.result_probabilities) ? board.result_probabilities : []
  return <div className="fixture-match">
    {children}
    <div className="fixture-chances" aria-label="Maç öncesi sonuç olasılıkları">
      {resultLabels.map((name, index) => <span key={name} className={board.actual_result === index ? 'actual' : undefined}
        title={board.actual_result === index ? 'Gerçekleşen sonuç' : undefined}>
        {name}<b>{percent(chances[index], true)}</b>
      </span>)}
    </div>
    <span className="fixture-expected">
      Beklenen toplam gol <b>{num(board.expected_goals, 2)}</b>
      {board.inconsistent_goals === true && <MetricHelp text="Kayıtlı toplam gol ortalaması, ayrı takım ortalamalarının toplamından farklı. Ayrıntıda özgün değerler görülebilir.">{''}</MetricHelp>}
    </span>
  </div>
}

export function CategoryPreview({ board }: { board: RecordData }) {
  const selected = new Map(rows(board.categories).map(row => [row.key, row]))
  const hasScore = Array.isArray(board.score)
  return <div className="fixture-categories" aria-label="Özgün tahmin ve gerçekleşen değer">
    {categories.map(([key, title], index) => {
      const row = selected.get(key)
      const isCount = index >= 3
      const prediction = isCount ? num(row?.expected, 2) : percent(row?.probability, true)
      const actual = numeric(row?.actual)
      const value = key === 'both_score' && actual !== undefined ? actual === 1 ? 'Var' : 'Yok' : num(actual)
      const explanation = isCount
        ? 'İşaret, gerçekleşenin kayıtlı ortalamaya göre durumunu gösterir.'
        : `İşaret, bu olayın gerçekleşip gerçekleşmediğini gösterir.${
            typeof row?.direction_correct === 'boolean'
              ? ` Maç öncesi en olası yön ${row.direction_correct ? 'doğruydu' : 'yanlıştı'}.`
              : numeric(row?.probability) === 0.5 ? ' İki yönün olasılığı eşit.' : ''
          }`
      return <div key={key} className="fixture-category" data-category={key} title={explanation}>
        <span>{title}</span>
        <span>{prediction}</span>
        <span className={actual === undefined ? 'muted-text' : undefined}>{value}</span>
        {hasScore ? <FixtureMark mark={row?.mark} isCount={isCount} /> : <span />}
      </div>
    })}
  </div>
}

export function VerifiedScore({ board }: { board: RecordData }) {
  return <div className="fixture-score-block">
    <b className="fixture-score">{scoreline(board.score)}</b>
    {Array.isArray(board.half_time) && <small>Devre {scoreline(board.half_time)}</small>}
  </div>
}

export function VerificationPreview({ board, status, evaluation }: { board: RecordData; status: unknown; evaluation?: unknown }) {
  if (!Array.isArray(board.score)) return <span className="muted-text">{status === 'finished'
    ? evaluation === 'quarantined' ? 'Kaynaklar çelişiyor' : 'Doğrulama bekliyor'
    : '—'}</span>

  const verdict = typeof board.result_correct === 'boolean' ? board.result_correct ? 'Doğru' : 'Yanlış'
    : board.result_tie === true ? 'Eşit olasılık' : '—'
  const eventN = numeric(board.positive_eligible) ?? 0
  const countN = numeric(board.count_eligible) ?? 0
  return <div className="fixture-check">
    <span>MS <b>{verdict}</b>{typeof board.result_correct === 'boolean' && <FixtureMark mark={board.result_correct ? 'yes' : 'no'} isCount={false}
      description={board.result_correct ? 'Maç sonucu tahmini doğru' : 'Maç sonucu tahmini yanlış'} />}</span>
    <MetricHelp text="Doğrulanmış ve tahmini bulunan üç olumlu olayın gerçekleşme sayısı.">
      Olaylar <b>{eventN ? `${num(board.positive_realized)}/${eventN}` : '—'}</b>
    </MetricHelp>
    <MetricHelp text="Doğrulanmış korner ve sarı kart sayılarından, maç öncesi ortalamayı aşanların sayısı. Eşitlik ayrı gösterilir.">
      Sayı aşıldı <b>{countN ? `${num(board.count_exceeded)}/${countN}` : '—'}</b>
    </MetricHelp>
  </div>
}

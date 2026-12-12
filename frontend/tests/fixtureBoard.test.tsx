import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { CategoryPreview, MatchPreview, VerificationPreview, VerifiedScore } from '../src/fixtureBoard'

const outcome = {
  result_probabilities: [0.38, 0.25, 0.37],
  actual_result: 0, expected_goals: 2.81, score: [2, 1], half_time: [0, 1],
  result_correct: true, positive_realized: 2, positive_eligible: 3, count_exceeded: 1, count_eligible: 2,
  categories: [
    { key: 'both_score', probability: 0.642, actual: 1, mark: 'yes', direction_correct: true },
    { key: 'over_2_5', probability: 0.724, actual: 3, mark: 'yes', direction_correct: true },
    { key: 'over_3_5', probability: 0.481, actual: 3, mark: 'no', direction_correct: true },
    { key: 'corners', expected: 8.82, actual: 11, mark: 'yes' },
    { key: 'yellow_cards', expected: 4, actual: 4, mark: 'equal' },
  ],
}

describe('compact fixture board', () => {
  it('shows exactly five rows and keeps event realization separate from prediction accuracy', () => {
    const html = renderToStaticMarkup(<CategoryPreview board={outcome} />)
    expect([...html.matchAll(/data-category="([^"]+)"/g)].map(match => match[1])).toEqual(
      ['both_score', 'over_2_5', 'over_3_5', 'corners', 'yellow_cards'],
    )
    expect(html).toContain('%48,1')
    expect(html).toContain('Maç öncesi en olası yön doğruydu')
    const over35 = html.split('data-category="over_3_5"')[1].split('data-category="corners"')[0]
    expect(over35).toContain('data-mark="no"')
    expect(html).toContain('data-mark="equal"')
    const summary = renderToStaticMarkup(<VerificationPreview board={outcome} status="finished" />)
    expect(summary).toContain('MS <b>Doğru</b>')
    expect(summary).toContain('Olaylar <b>2/3</b>')
    expect(summary).toContain('Sayı aşıldı <b>1/2</b>')
  })

  it('highlights the actual result and shows only the stored total goal mean', () => {
    const match = renderToStaticMarkup(<MatchPreview board={outcome}>Ev – Deplasman</MatchPreview>)
    expect(match).toContain('class="actual"')
    expect(match).toContain('MS 1<b>%38')
    expect(match).toContain('Beklenen toplam gol <b>2,81</b>')
    expect(renderToStaticMarkup(<VerifiedScore board={outcome} />)).toContain('Devre 0–1')
  })

  it('leaves upcoming and unverified events neutral and preserves missing values', () => {
    const pending = renderToStaticMarkup(<CategoryPreview board={{ categories: outcome.categories.slice(0, 3).map(({ key, probability }) => ({ key, probability })) }} />)
    expect(pending).not.toContain('data-mark=')
    const partial = renderToStaticMarkup(<CategoryPreview board={{ score: [0, 0], categories: [{ key: 'yellow_cards', expected: 4 }] }} />)
    expect(partial).toContain('data-mark="unavailable"')
    expect(partial).not.toContain('data-mark="no"')
    expect(renderToStaticMarkup(<VerificationPreview board={{}} status="finished" />)).toContain('Doğrulama bekliyor')
    expect(renderToStaticMarkup(<VerificationPreview board={{ ...outcome, result_correct: false }} status="finished" />)).toContain('MS <b>Yanlış</b>')
  })
})

import { describe, expect, it } from 'vitest'
import { endpoint, numeric } from '../src/api'
import { dateTime, localDay, percent, scoreline, usd } from '../src/format'
import { factorExplanation, label } from '../src/labels'

describe('dashboard presentation', () => {
  it('uses the Istanbul date across the UTC day boundary', () => {
    expect(dateTime('2026-12-07T21:03:00Z', 'time')).toBe('00:03')
    expect(localDay(0, Date.parse('2026-12-07T21:03:00Z'))).toBe('2026-12-08')
  })
  it('distinguishes unknown measurements from observed zero', () => {
    expect(usd(undefined)).toBe('Bilinmiyor')
    expect(usd(0)).toBe('$0')
    expect(percent(null)).toBe('—')
    expect(percent(0.63, true)).toBe('%63')
    expect(numeric('')).toBeUndefined()
    expect(scoreline([0, 0])).toBe('0–0')
  })
  it('preserves independent URL filters and encodes user search terms', () => {
    const query = new URL(endpoint('/football/fixtures', { q: 'AEK & Roma', page: 2, status: '' }), 'http://127.0.0.1:8000')
    expect(query.searchParams.get('q')).toBe('AEK & Roma')
    expect(query.searchParams.get('page')).toBe('2')
    expect(query.searchParams.has('status')).toBe(false)
  })
  it('localizes registry names and preserves dynamic definitions', () => {
    expect(label('venue_attack_defence')).toContain('hücum')
    expect(factorExplanation('new_test_factor', 'Test definition')).toBe('Test definition')
    expect(label('corners_at_least_10')).toBe('Toplam korner ≥ 10')
  })
})

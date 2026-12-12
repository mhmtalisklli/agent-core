import { expect, test } from '@playwright/test'

const menu = 'Kontrol merkezi sayfaları'
const paths = [
  ['Genel Bakış', 'Genel Bakış'], ["Agent’lar", "Agent'lar"], ['Görevler', 'Görevler'],
  ['Futbol', 'Futbol'], ['Performans', 'Performans'], ['Faktörler', 'Faktörler'],
  ['Faktör Keşifleri', 'Faktör Keşifleri'], ['Modeller', 'Modeller'], ['Veri Merkezi', 'Veri Merkezi'],
  ['API ve Kotalar', 'API ve Kotalar'], ['Aktivite ve Loglar', 'Aktivite ve Loglar'], ['Sistem', 'Sistem'],
]

test('the local build renders live records across every primary page', async ({ page, request }) => {
  const errors: string[] = []
  page.on('pageerror', error => errors.push(error.message))
  page.on('response', response => {
    if (response.url().includes('/api/control/') && response.status() >= 400) errors.push(`${response.status()} ${response.url()}`)
  })
  const headers = { 'X-AgentCore-Client': 'dashboard' }
  const overview = await (await request.get('/api/control/overview', { headers })).json()
  expect(overview.agents).toBeGreaterThan(0)
  expect(overview.football.registry.total).toBeGreaterThan(0)
  await page.goto('/')
  for (const [nav, title] of paths) {
    await page.getByRole('navigation', { name: menu }).getByRole('link', { name: nav, exact: true }).click()
    await expect(page.getByRole('heading', { name: title, exact: true, level: 1 })).toBeVisible()
    await expect(page.getByText('Kayıtlar yükleniyor…').first()).toHaveCount(0, { timeout: 15_000 })
  }
  await page.getByRole('navigation', { name: menu }).getByRole('link', { name: 'Futbol', exact: true }).click()
  await page.getByRole('tab', { name: 'Dünün maçları' }).click()
  await expect(page.getByRole('table').first()).toBeVisible()
  const firstMatch = page.locator('main tbody .row-link').first()
  await firstMatch.click()
  await expect(page.getByRole('dialog')).toContainText('İlk model tahmini')
  await page.getByRole('button', { name: 'Ayrıntıyı kapat' }).click()
  await page.getByRole('tab', { name: 'Tarihsel maçlar' }).click()
  await expect(page.getByRole('button', { name: 'Sonraki sayfa' })).toBeEnabled()
  await page.getByRole('button', { name: 'Sonraki sayfa' }).click()
  await expect(page.locator('.pagination')).toContainText('2 /')
  await page.getByRole('navigation', { name: menu }).getByRole('link', { name: 'Faktörler', exact: true }).click()
  await page.getByRole('searchbox', { name: 'Faktör veya kaynak ara' }).fill('sahaya göre')
  await expect(page.getByRole('link', { name: 'Sahaya göre hücum ve savunma', exact: true })).toBeVisible()
  await page.getByRole('button', { name: 'Yenile' }).click()
  await expect(page.getByRole('searchbox', { name: 'Faktör veya kaynak ara' })).toHaveValue('sahaya göre')
  await page.getByRole('link', { name: 'Sahaya göre hücum ve savunma', exact: true }).click()
  await expect(page.getByRole('dialog')).toContainText('Öğrenilen katsayılar')
  await page.keyboard.press('Escape')
  await expect(page.getByRole('dialog')).toHaveCount(0)
  await Promise.all([
    page.waitForResponse(response => new URL(response.url()).searchParams.get('q') === 'no_such_factor_92804'),
    page.getByRole('searchbox', { name: 'Faktör veya kaynak ara' }).fill('no_such_factor_92804'),
  ])
  await expect(page.getByText('Bu seçim için kayıt bulunamadı.')).toBeVisible()
  await page.getByRole('searchbox', { name: 'Faktör veya kaynak ara' }).clear()
  await page.getByRole('tab', { name: 'Kategori ısı haritası' }).click()
  await expect(page.locator('.heatmap .used').first()).toBeVisible()
  await page.getByRole('button', { name: 'Koyu tema' }).click()
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark')
  expect(errors).toEqual([])
})

test('narrow layout keeps navigation and content available', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/')
  await page.getByRole('button', { name: 'Menüyü aç' }).click()
  await page.getByRole('navigation', { name: menu }).getByRole('link', { name: 'Futbol', exact: true }).click()
  await expect(page.getByRole('heading', { name: 'Futbol', exact: true, level: 1 })).toBeVisible()
  await expect(page.getByRole('button', { name: 'Menüyü aç' })).toHaveAttribute('aria-expanded', 'false')
  await expect(page.getByRole('table').first()).toBeVisible()
  const widths = await page.evaluate(() => ({ body: document.body.scrollWidth, viewport: innerWidth }))
  expect(widths.body).toBeLessThanOrEqual(widths.viewport + 1)
})

test('a failed refresh leaves the last measurement visible and marks it stale', async ({ page }) => {
  await page.goto('/')
  const agents = page.locator('.stat').filter({ hasText: "Agent'lar" }).locator('strong')
  await expect(agents).toHaveText(/\d+/)
  const previous = await agents.textContent()
  await page.route('**/api/control/overview', route => route.abort('connectionfailed'))
  await page.getByRole('button', { name: 'Yenile' }).click()
  await expect(page.getByRole('alert')).toContainText('Son alınan ölçüm gösteriliyor.')
  await expect(page.getByText(/Önceki ölçüm/)).toBeVisible()
  await expect(agents).toHaveText(previous!)
})

test('football shows saved probabilities, category evidence and the original result evaluation', async ({ page, request }) => {
  type FixtureRow = { id: string; home: string; away: string; frozen_record?: string; board: {
    result_probabilities?: number[]; result_correct?: boolean; score?: [number, number];
    categories: { key: string; actual: number | null; mark: string | null }[];
  } }
  const headers = { 'X-AgentCore-Client': 'dashboard' }
  const football = '/api/control/football/fixtures'
  const fixtures = async (view: string): Promise<FixtureRow[]> => {
    const response = await request.get(football, { params: { view, size: 100 }, headers })
    expect(response.ok()).toBeTruthy()
    return (await response.json()).items
  }
  const recent = (await fixtures('today')).find(row => row.board.result_probabilities?.length === 3)
  const settled = (await fixtures('yesterday')).find(row => typeof row.board.result_correct === 'boolean' && row.board.score)
  test.skip(!recent || !settled, 'The operational database has no saved current and settled previous day fixture pair')
  const match = (row: FixtureRow) => `${row.home} – ${row.away}`
  const percent = new Intl.NumberFormat('tr-TR', { maximumFractionDigits: 1 })
  await page.goto('/#football')
  await page.getByRole('searchbox', { name: 'Takım veya organizasyon ara' }).fill(recent!.home)
  const todayMatch = page.getByRole('row').filter({ hasText: match(recent!) })
  const result = todayMatch.getByLabel('Maç öncesi sonuç olasılıkları')
  for (const probability of recent!.board.result_probabilities!) await expect(result).toContainText(`%${percent.format(probability * 100)}`)
  const categoryLabels = ['KG Var', '2,5 Üst', '3,5 Üst', 'Korner', 'Sarı Kart']
  await expect(todayMatch.locator('.fixture-category > span:first-child')).toHaveText(categoryLabels)
  if (!recent!.board.score) await expect(todayMatch.locator('.fixture-mark')).toHaveCount(0)
  await expect(todayMatch).not.toContainText('Güvenilir bir sonuç seçmek için kanıt yetersiz')
  await expect(todayMatch.getByRole('link', { name: match(recent!) })).toHaveAttribute(
    'href', new RegExp(`forecast=${encodeURIComponent(recent!.frozen_record!)}$`),
  )
  await todayMatch.getByRole('link', { name: match(recent!) }).click()
  const detail = page.getByRole('dialog')
  await expect(detail).toContainText('Tahminde kullanılan son veri zamanı')
  for (const heading of ['Maç sonucu dağılımı', 'Goller ve kesin skor', 'İlk yarı', 'İkinci yarı', 'Kornerler', 'Kartlar', 'Şutlar', 'İsabetli şutlar', 'Diğer kayıtlı kategoriler']) {
    await expect(detail.locator('.forecast-section > summary').filter({ hasText: new RegExp(`^${heading}(?:$|[^a-z])`) }).first()).toBeVisible()
  }
  const goals = detail.locator('.forecast-section').filter({ has: page.locator('summary', { hasText: 'Goller ve kesin skor' }) })
  await goals.locator('summary').first().click()
  await expect(goals.getByRole('heading', { name: 'İki takımın da gol atması' })).toBeVisible()
  await expect(goals.getByRole('heading', { name: 'Ev sahibi golleri' })).toBeVisible()
  await expect(goals.getByText(/Kalan \d+ olasılık/).first()).toBeVisible()
  const corners = detail.locator('.forecast-section').filter({ has: page.locator('summary', { hasText: 'Kornerler' }) })
  await corners.locator('summary').first().click()
  await expect(corners.locator('.forecast-section-body')).toBeVisible()
  const cornerResult = corners.locator('[data-target="corners"]')
  if (await cornerResult.count()) {
    await expect(cornerResult).toContainText('Beklenen değer')
    await expect(cornerResult).toContainText('dağılım aralığı')
    await expect(cornerResult).toContainText('Kayıtlı ortalama ve dağılım parametrelerinden')
    await expect(cornerResult.getByRole('columnheader', { name: 'Model olasılığı' }).first()).toBeVisible()
  }
  const cards = detail.locator('.forecast-section').filter({ has: page.locator('summary', { hasText: 'Kartlar' }) })
  await cards.locator('summary').first().click()
  for (const type of ['yellow_cards', 'red_cards']) {
    const cardResult = cards.locator(`[data-target="${type}"]`)
    if (await cardResult.count()) await expect(cardResult.getByRole('table').first()).toBeVisible()
  }
  await expect(detail.getByRole('heading', { name: 'Kaynak ve gözlenen istatistikler' })).toHaveCount(0)
  await detail.getByText('Teknik kanıtlar ve kaynaklar', { exact: true }).click()
  await expect(detail.getByRole('heading', { name: 'Kaynak ve gözlenen istatistikler' })).toBeVisible()
  await page.getByRole('button', { name: 'Ayrıntıyı kapat' }).click()
  await page.getByRole('tab', { name: 'Dünün maçları' }).click()
  await page.getByRole('searchbox', { name: 'Takım veya organizasyon ara' }).fill(settled!.home)
  const yesterdayMatch = page.getByRole('row').filter({ hasText: match(settled!) })
  await expect(yesterdayMatch).toContainText(settled!.board.score!.join('–'))
  await expect(yesterdayMatch.getByText(settled!.board.result_correct ? 'Doğru' : 'Yanlış', { exact: true })).toBeVisible()
  await expect(yesterdayMatch.locator('.fixture-category > span:first-child')).toHaveText(categoryLabels)
  await expect(yesterdayMatch.locator('.fixture-chances .actual')).toHaveCount(1)
  for (const row of settled!.board.categories) {
    const category = yesterdayMatch.locator(`[data-category="${row.key}"]`)
    await expect(category.locator('.fixture-mark')).toHaveAttribute('data-mark', row.mark ?? 'unavailable')
  }
  await yesterdayMatch.getByRole('link', { name: match(settled!) }).click()
  await expect(detail.getByRole('heading', { name: 'İlk model tahmini ve gerçekleşen sonuç' })).toBeVisible()
  await expect(detail.getByRole('columnheader', { name: /Log kaybı/ })).toBeVisible()
})

test('performance opens an exact delivered forecast and a settled count target', async ({ page, request }) => {
  const headers = { 'X-AgentCore-Client': 'dashboard' }
  const endpoint = '/api/control/football/performance'
  const resultResponse = await request.get(endpoint, { headers })
  const countResponse = await request.get(endpoint, { headers, params: { category: 'corners', population: 'snapshots' } })
  expect(resultResponse.ok() && countResponse.ok()).toBeTruthy()
  const result = await resultResponse.json()
  const counts = await countResponse.json()
  const report = result.reports[0]
  test.skip(!report || !counts.states.settled, 'The local database has no delivered report or verified corner outcome')

  await page.goto('/#performance')
  await page.getByRole('combobox', { name: 'Telegram raporu' }).selectOption(report.id)
  await page.getByRole('combobox', { name: 'Görünüm' }).selectOption('snapshots')
  const published = page.locator('section').filter({ has: page.getByRole('heading', { name: 'Tahmin kayıtları' }) })
  await expect(published.getByText('Telegram kaydı', { exact: false })).toBeVisible()
  const deliveredMatch = published.getByRole('link').first()
  await expect(deliveredMatch).toHaveAttribute('href', new RegExp(`forecast=${encodeURIComponent(report.forecast)}$`))
  await deliveredMatch.click()
  await expect(page.getByRole('dialog').getByRole('combobox', { name: 'Gösterilen maç önü tahmini' })).toHaveValue(report.forecast)
  await page.getByRole('button', { name: 'Ayrıntıyı kapat' }).click()

  await page.goto('/#performance')
  await page.getByRole('combobox', { name: 'Telegram raporu' }).selectOption('')
  await page.getByRole('combobox', { name: 'Olay' }).selectOption('corners')
  await expect(page.getByRole('columnheader', { name: 'Gerçekleşen / hedef kapsama' }).first()).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Aynı maçlarda referans ve araştırma modeli' })).toBeVisible()

  const firstSettled = counts.snapshots.items.find((row: { state: string }) => row.state === 'settled')
  if (!firstSettled) {
    await page.getByRole('combobox', { name: 'Dönem' }).selectOption('yesterday')
  }
  const settled = page.getByRole('row').filter({ hasText: 'Sonuç doğrulandı' }).first()
  await expect(settled).toBeVisible()
  await settled.getByRole('link').click()
  const cornerGroup = page.getByRole('dialog').locator('.forecast-section').filter({ has: page.locator('summary', { hasText: 'Kornerler' }) })
  await cornerGroup.locator('summary').first().click()
  const corner = cornerGroup.locator('[data-target="corners"]')
  await expect(corner).toContainText('Beklenen değer')
  await expect(corner).toContainText('Gerçekleşen')
  await expect(corner).toContainText('Mutlak hata')
  await expect(corner).toContainText(/Aralık (içinde|dışında)/)
})

test('learning and inference budget panels display persisted evidence without activating paid access', async ({ page, request }) => {
  const headers = { 'X-AgentCore-Client': 'dashboard' }
  const study = await request.get('/api/control/football/learning', { headers })
  expect(study.ok()).toBeTruthy()
  const learned = await study.json()
  expect(learned.completed).toBeGreaterThan(0)
  expect(learned.models.some((model: { state: string }) => model.state === 'preferred')).toBeTruthy()
  await page.goto('/#performance?view=learning')
  await expect(page.getByRole('heading', { name: 'Gerçek tahmin hatalarından öğrenme' })).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Eğitim geçmişi ve model seçimi' })).toBeVisible()
  await expect(page.getByRole('cell', { name: /Tercih edilen/ })).toBeVisible()
  const budget = await request.get('/api/control/efficiency', { headers })
  expect(budget.ok()).toBeTruthy()
  const currentPolicy = (await budget.json()).premium
  expect(currentPolicy.premium_enabled).toBe(false)
  expect(currentPolicy.ordinary_route).toBe('FREE_ONLY')
  await page.goto('/#usage')
  await page.getByRole('tab', { name: 'Yapay zekâ verimliliği ve bütçe' }).click()
  await expect(page.getByRole('heading', { name: 'Ücretli araştırma bütçesi' })).toBeVisible()
  await expect(page.getByText(currentPolicy.mode === 'FREE_FIRST'
    ? 'Gerekirse ayrı iş onayıyla'
    : 'Açık onaylı plan yok', { exact: true })).toBeVisible()
  const denied = await request.post('/api/control/actions', {
    headers: { ...headers, Origin: new URL(page.url()).origin },
    data: { operation: 'stop_premium', target: 'premium', confirm: true, request_id: crypto.randomUUID() },
  })
  expect(denied.status()).toBe(401)
})


test('the one-time transfer shows the reviewed prices and the recorded stage', async ({ page, request }) => {
  const headers = { 'X-AgentCore-Client': 'dashboard' }
  const response = await request.get('/api/control/efficiency', { headers })
  expect(response.ok()).toBeTruthy()
  const { premium } = await response.json()
  const { transfer } = premium
  test.skip(!transfer.plan, 'The local installation has no prepared transfer plan')
  expect(premium.mode).toBe('FREE_ONLY')
  expect(transfer.protected_reserve_usd).toBe('4')
  await page.goto('/#usage')
  await page.getByRole('tab', { name: 'Yapay zekâ verimliliği ve bütçe' }).click()
  const plan = page.getByRole('heading', { name: 'Tek seferlik bilgi aktarımı' })
  await expect(plan).toBeVisible()
  if (transfer.settled) {
    expect(premium.premium_enabled).toBe(false)
    expect(transfer.authorized).toBe(false)
    expect(premium.reserved_usd).toBe('0')
    await expect(page.getByText('Ücretli istekler sonuçlandı')).toBeVisible()
    for (const [scope, review] of Object.entries(transfer.tracks)) {
      const track = transfer.plan.planned_tracks.find((row: { track: string }) => row.track === scope)
      const row = page.getByRole('row').filter({ hasText: track.revision })
      const status = (review as { status: string }).status
      expect(['validated_review', 'invalid_review']).toContain(status)
      await expect(row.locator('summary')).toContainText(status === 'validated_review' ? 'Yanıt doğrulandı' : 'Yanıt doğrulanamadı')
    }
  } else {
    const subtitle = transfer.authorized ? 'Yerel operatör onayı kaydedildi' : 'Hazır · Etkinleştirme onayı bekleniyor'
    await expect(page.getByText(subtitle)).toBeVisible()
  }
  for (const name of ['openai/gpt-6.2-astra', 'google/gemini-4-neon', 'anthropic/claude-opus-5.5']) {
    const track = transfer.plan.planned_tracks.find((row: { model: string }) => row.model === name)
    expect(track).toBeDefined()
    await expect(page.getByRole('row').filter({ hasText: track.revision })).toContainText(name)
  }
  if (transfer.comparison) {
    await page.getByText('Yerel model ölçümü', { exact: true }).click()
    await expect(page.getByText(`${transfer.baseline.grounded_selection} → ${transfer.comparison.grounded_selection}`, { exact: true }).first()).toBeVisible()
  }
})

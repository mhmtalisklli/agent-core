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
  await expect(page.getByRole('dialog')).toContainText('İlk araştırma kaydı')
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

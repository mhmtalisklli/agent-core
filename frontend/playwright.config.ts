import { defineConfig } from '@playwright/test'

export default defineConfig({
  testDir: './tests/browser',
  fullyParallel: false,
  timeout: 90_000,
  use: {
    baseURL: process.env.AGENTCORE_DASHBOARD_URL ?? 'http://127.0.0.1:8000',
    channel: process.env.AGENTCORE_BROWSER_CHANNEL ?? 'chrome',
    viewport: { width: 1440, height: 1000 },
    reducedMotion: 'reduce',
    colorScheme: 'light',
  },
})

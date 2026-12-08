# Local control center

Use the managed AgentCore service and PostgreSQL database. The single browser
endpoint is `http://127.0.0.1:8000/`. Node is only needed for building the
frontend. The running service delivers the production bundle from `frontend/dist`.

From the AgentCore checkout root:

```sh
uv sync --locked
npm --prefix frontend ci --no-audit --no-fund
npm --prefix frontend run build
.venv/bin/python -m agentcore.local.cli setup
.venv/bin/python -m agentcore.local.cli start
```

To reload an already running service after rebuilding the bundle or changing
backend code, keep PostgreSQL running:

```sh
.venv/bin/python -m agentcore.local.cli restart --app-only
```

The optional `AGENTCORE_DASHBOARD_PORT` and `AGENTCORE_DASHBOARD_ENABLED` values
belong to the protected local AgentCore runtime settings. The managed listener
always binds to IPv4 loopback and accepts `localhost` and `127.0.0.1`. Restart
the managed service after changing its local settings.

Read navigation and filtering are available immediately on the local origin.
The confirmation form uses the existing local operator bearer credential for
cancel, pause, resume, and supported scheduled retries. The credential remains
scoped to that confirmation request. Pause applies to future dispatches. Retry creates a fresh scheduler
occurrence for a failed scheduled task.

## Data provenance and freshness

- Workflow attempts, events, scheduler occurrences and provider receipts
  come from their operational PostgreSQL ledgers. Future skips under the
  scheduler skip policy are recorded as structured activities.
- Football fixture and data views use canonical observations, PitchAPI
  checkpoints and reconciliations. Provider counts include reconciled and source-only
  observations. The PitchAPI request ledger uses UTC days.
- Model and factor views use the immutable research and accountability records.
  Numeric input counts are scoped by target. Standardized coefficients, tree
  split counts and changes after neutralizing a factor describe different measurements.
- Football performance binds completed outcomes to original audited forecasts.
  Independent forward results and historical archive comparisons have separate views.
- Per-agent last activity comes from its recorded attempts. Worker and scheduler
  heartbeats have separate values.
  Unknown provider quota and unknown cost use distinct display states from zero.

## Development checks

Frontend tests and the production build run in GitHub Actions. The browser
suite uses the managed service and actual records on the local machine:

```sh
npm --prefix frontend test
npm --prefix frontend run build
npm --prefix frontend run test:browser
```

The browser suite uses locally installed Google Chrome. Set
`AGENTCORE_DASHBOARD_URL` for a different local port or
`AGENTCORE_BROWSER_CHANNEL` for a different installed Chromium channel.

# TASK-010 — Statistical football research and enrichment

- [Features and leakage-safe replay](../football/research/features.md)
- [Models, backtesting and calibration](../football/research/modeling.md)
- [Immutable predictions, audit, commands and public analysis](../football/research/predictions.md)

All ten competitions remain in scope. Football-Data.org was authenticated with
the owner's Free account key and current Champions League fixtures and standings
were verified. Domestic dated records are reconciled on the configured
competition, season, explicit team names/aliases and stage. Score conflicts
remain in reconciliation evidence and are excluded from the enrichment.
Restricted source records stay local. API-Football needs its own free key and
provider-side Free subscription response. Europa League current data is outside
the verified free catalog and remains unavailable.

Configure a reviewed acquisition locally with the hidden token prompt and
execute an authenticated bound request only with the owner's free-account
affirmation.

```sh
.venv/bin/python -m agentcore.local.cli football key football_data
.venv/bin/python -m agentcore.local.cli football enrich football_data uefa_cl --owner-free
```

The public-CC0 archive backfill was bounded to reviewed seasons. The existing
acquisition and platform schedules remain active. Digest follows ingestion at
10:15 Friday Istanbul time. Feature refresh, prospective research and audit
run daily. Backtesting runs weekly. Scheduled failures cannot activate
alternative paid data or model services.

## Local acceptance, 7 December 2026

PostgreSQL held 16,079 canonical matches across ten competitions, including
2,814 current-season fixtures, 1,022 current-season results and 2,474 verified
current-season UTC kickoff times. The archive reached five prior seasons in
seven domestic leagues and two in Süper Lig. Current Europa League remained
unavailable. Thirty-four Portuguese matches remained unmatched by team name.

The [held-out summary](../../evaluations/task010-heldout-summary.json) covers
2,436 test matches across nine competitions. Elo led by accuracy (51.72%) and
log loss (1.002). Europa League had insufficient regulation-time labels.
Prospective records included five numerical forecasts and 29 abstentions.
The audit inspected all 34 records and rejected synthetic future evidence.
Telegram accepted the scheduled research report attachment. New inbound
commands were exercised in automated checks.

Groq validated a public-only structured response at USD 0. Gemini was blocked
by the local daily request budget during this acceptance run. The test suite
passed 152 tests with 79% aggregate coverage.

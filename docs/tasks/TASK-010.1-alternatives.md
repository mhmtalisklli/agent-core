# TASK-010.1 — Alternative football data sources

| Provider | Current-season findings and decision |
| --- | --- |
| [PitchAPI](https://pitchapi.dev/leagues) | The public 2026/27 catalog lists all ten target competitions. Authentication is required to verify actual fields on the free account. The [reference](https://pitchapi.dev/docs) specifies 15,000/day and 600/minute, with a separate 60/minute live limit. Free reads the current and previous seasons. Published terms allow local research, storage and derivative work, subject to third-party rights. The plans page has stale contradictory history/endpoint copy, so verify actual scope and quota before storing data. Dedicated injury and suspension routes were not found in the OpenAPI contract. |
| [API-Football on RapidAPI](https://rapidapi.com/api-sports/api/api-football-v1/pricing) | Official distribution confirmed by [API-Football terms](https://www.api-football.com/terms). Match/player statistics, lineups, injuries and events exist in the vendor product. Current-season entitlement, xG, storage/research permission and an enforceable zero-cost cap were not verified. The [marketplace](https://docs.rapidapi.com/docs/connecting-to-an-api) describes request and bandwidth overages. No subscription or credential use. |
| [Sportmonks](https://www.sportmonks.com/football-api/free-plan/) | Permanent free plan covers Denmark and Scotland, neither in project scope. Authentication is required. [Rate limit documentation](https://docs.sportmonks.com/v3/api/rate-limit) describes 3,000 calls/hour/entity for default plans. Public guidance and the [agreement](https://www.sportmonks.com/terms-of-service/) conflict on storage. No trial or activation. |
| [TheSportsDB](https://api.thesportsdb.com/docs/api) | Shared public V1 test key, 30/minute documented, 15 rows per season response. Seven target competitions returned 15 matching 2026/27 rows each. Portugal and the two UEFA competitions hit HTTP 429 before confirmation. Three match-detail probes produced no verified samples. [Terms](https://www.thesportsdb.com/docs_terms_of_use.php) permit development/testing and local caching within plan terms. Continuous feed ingestion stays disabled. |

The Research Agent includes all four in its daily inventory. Development probes
and authenticated provider requests reserve a local quota-ledger slot per HTTP
attempt, including errors. No raw TheSportsDB feed content is retained.
PitchAPI research samples remain local in append-only evidence and do not feed
the production analysis or prediction engine.

Create a free key through [PitchAPI](https://pitchapi.dev/get-api-key) with no
payment method. From the repository, enter it at the hidden prompt, then run
the read-only catalog and optional match research.

```sh
.venv/bin/python -m agentcore.local.cli football key pitchapi
.venv/bin/python -m agentcore.local.cli football pitch-research --owner-free
.venv/bin/python -m agentcore.local.cli football pitch-research tur_sl --owner-free
```

The adapter requires a verified 15,000/day quota header on each successful
response and an explicitly free, uniquely identified current-season catalog
entry. Samples preserve provider field definitions. Predicted XIs are distinct
from confirmed starting lineups. Shot-level xG is recorded separately from
goals and cannot be used as a substitute for an injury or suspension feed.

## Authenticated acceptance

PitchAPI verified its 15,000/day free quota and unique current-season entries
for all ten target competitions. The three completed-match samples returned
match and player statistics, confirmed lineups, events and shot xG. Counts of
shots with xG were 35 (Süper Lig), 36 (Europa League) and 33 (Champions League).
The two UEFA season listings returned 144 rows and 90 finished matches each.
Süper Lig returned 468 source rows and 125 finished matches. The discrepancy
with the 306 canonical fixtures is unresolved. Source fixtures were not
merged into the canonical schedule.

Once an owner-triggered authenticated probe succeeds, the daily agent may
refresh one rotating competition sample for that season. Local quotas still
apply. After the initial acceptance the provider reported 14,978 requests
remaining. The owner-supplied SportAPI7 sample is an Eerste Divisie event
outside the ten-competition scope. Its vendor describes Sofascore-origin data.
No evidence establishes upstream storage or statistical research rights for
this integration, or a hard zero-cost boundary for the RapidAPI account.
SportAPI7 remains disabled. Do not use an exposed key.

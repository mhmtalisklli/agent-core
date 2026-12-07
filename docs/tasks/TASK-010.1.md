# TASK-010.1 — Football data enrichment

The ten-competition catalog remains in scope. The operational prediction and
analysis workflows retain their existing contracts.

## Source decisions

| Source | Verification and use |
| --- | --- |
| [OpenLigaDB](https://openligadb.de/en/terms-of-use) | Keyless, user-contributed ODbL 1.0 data with attribution. Bundesliga corroboration and the 2026/27 Europa League league phase only. The normalized row keeps the source match ID and only accepts a named 90-minute score. |
| [Football Charts](https://www.football-charts.com/developers) | Live league catalog, Turkish current fixtures and results, previous-season results, and standings verified. Keyless 25/day/IP, with local limits. Data by football-charts.com, for the owner's private research. No raw redistribution. Ignore upstream model probabilities. No Europa League in the live catalog. |
| [Football-Data.org](https://www.football-data.org/coverage) | Existing free account, eight authorized competition team and squad responses. Portuguese alias reviewed. Keep provider data local. |
| [API Ninjas](https://api-ninjas.com/pricing) | Soccer endpoints advertise all ten competitions. The free account permits 3,000/month and 100/hour for demos but forbids storage. Closed before key access or request reservation. Live endpoint availability for this account remains untested. |
| [API-Football](https://www.api-football.com/pricing) | No protected credential present. Existing adapter verifies the free subscription first, then the documented league and season coverage response. Free plan limits seasons and has 100 requests per day. |
| [OpenFootball](https://github.com/openfootball/football.json) | Primary CC0 archive remains intact. Current and historical fixture gaps are reported separately. |
| [Wyscout](https://doi.org/10.6084/m9.figshare.7770599) | CC BY 4.0. Pappalardo and Massucco, *Events*, 2019. The 77,323,413-byte archive was downloaded to a local temporary location and verified by the bounded importer. Only the 2017/18 regular-time events of five provisioned domestic leagues are summarized. See [the dataset paper](https://doi.org/10.1038/s41597-019-0247-7). |
| [StatsBomb](https://github.com/hudl/open-data/blob/master/LICENSE.pdf) | Research use, logo attribution for publications, no external redistribution or commercial exploitation. The provider requests user registration. License checked, event data left disabled for this workflow. |
| [IMPECT](https://github.com/ImpectAPI/open-data/blob/main/LICENSE.pdf) | Bundesliga 2023/24 research dataset, attributed use, no external transfer or commercial use. License checked. No production ingest or training use verified. |
| Official and third-party news | TFF has public disciplinary pages, but authorized automated reuse was not verified. UEFA terms prohibit scraping and model use. Transfermarkt prohibits automated access and AI training. No reviewed official club, Sofascore, FotMob or Understat ingestion connector was activated. |

Football Charts advanced statistics require paid access and its API has no
player data. Squad listings are rosters, with availability, injury, suspension
and lineup left unknown. The Wyscout import preserves provider-specific event
definitions, source match and team identifiers, retrieval time, deduplication
and archive hash. It never enters the current fixture store or prediction
training. An on-target tag is a Wyscout-specific measure. The selected archive
does not provide a verified xG series.

## Local operations

Run the hidden prompt from this repository when an official free API-Football
key is available. An API-Sports direct key is expected by the configured host.

```sh
.venv/bin/python -m agentcore.local.cli football key api_football
.venv/bin/python -m agentcore.local.cli football api-coverage tur_sl --owner-free
.venv/bin/python -m agentcore.local.cli football api-coverage uefa_el --owner-free
```

The coverage command checks the provider-side plan before querying league
capabilities. It reports what the provider advertises for the authenticated
season. A capability flag is not an observed data value.

The data research agent compares reviewed, bounded public catalogs each day
at 09:17 Europe/Istanbul. Its report fingerprint omits timestamps and usage
counters so repeating the same catalog does not send another notification.
New catalog entries are recommendations for review. Pricing, license and
access claims are manually reviewed source metadata, not automated contract
interpretation. Research and coverage snapshots append to existing PostgreSQL
research persistence. Run `/footballcoverage`, `/footballmissing`,
`/footballresearchsources` or `/footballdatastatus` as the authorized owner.
No public source URLs are accepted from chat.

## Local acceptance

The 2026/27 fixture set increased from 2,814 to 2,958, results from 1,022 to
1,207, and verified UTC kickoff observations from 2,474 to 2,784.
Süper Lig has 132 verified UTC times. Primeira Liga has 306 out of 306
matched. OpenLigaDB added 144 Europa League fixtures and 90 completed results.
Canonical records increased from 16,079 to 16,223. Supplemental coverage
includes 168 squad records with 4,684 provider player entries counted per
competition and 1,826 historical match event summaries. Player totals across
competitions can overlap. The previous Turkish season has 306 independently
observed kickoffs in supplemental data.

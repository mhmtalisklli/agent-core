# Football ingestion and commands

The default source reads fixed OpenFootball files. JSON is used for eight
domestic leagues where present. The bounded TXT parser handles Turkish Süper
Lig current season and the reviewed UEFA archives. It validates declared match
counts and the result format before import. No arbitrary URL or file path is
accepted from chat. For an explicitly reviewed free account, configure the
provider in the local competition catalog and set `free_account_approved`.
Store a football credential using the hidden interactive prompt.

```sh
.venv/bin/python -m agentcore.local.cli football key football_data
.venv/bin/python -m agentcore.local.cli football key api_football
```

Current fixtures and results share one daily import at 08:35 Istanbul because
the upstream snapshot is generated daily. Separate match data and historical
workflows may be requested manually. Team intelligence and data audit run once
daily. The weekly digest runs Friday at 08:30 Istanbul. News is manual and only
reports source availability until a permitted feed is configured. The default
request budget is 12/day. Each real HTTP attempt reserves one request in UTC
and the ingestion fan-out is limited to two concurrent downloads. The provider
can apply stricter limits. A rate-limited request is not retried.

| Telegram command | Effect |
| --- | --- |
| `/football`, `/leagues` | Show persisted scope and competition availability |
| `/fixtures tur_sl`, `/results uefa_el:2024-25` | Read saved fixtures and results |
| `/standings eng_pl`, `/team tur_sl:Galatasaray` | Compute descriptive form from available scores |
| `/footballsources`, `/footballquality` | Show source, quota or latest quality report |
| `/footballsync`, `/footballdigest` | Submit the reviewed workflow as the paired operator |
| `/report <run-id>` | Fetch a verified artifact owned by the operator |

`/runnow football_history` imports the reviewed 2025/26 snapshot. The Europa
League archive additionally supports 2024/25. The regular 2025/26 Europa
League dataset from this source covers qualifying matches only.

## Data dictionary and quality

`source_date` is the publisher's match date. `kickoff` remains null when the
source does not establish a reliable timezone. `result` is the source score
and half-time is present only when observed. An upcoming listing is not an
official confirmation, and missing scores are never converted to zero.
Source-specific statistics and xG are nullable. Country and tournament naming
is preserved. Calculated standings use simple points and do not imply the
league's official tie-breakers or disciplinary deductions. Injury, squad and
news are unknown unless a permitted source supplies evidence.

`retrieved_at` records local observation in UTC and is the conservative
information availability boundary. A correction creates a new revision.
Identical observations reuse the prior canonical record. An as-of query selects
the latest revision at or before its cutoff. Reports display the timestamp of
the latest changed observation; that timestamp does not claim the dataset is
currently complete. Audit counts date-only fixtures, missing scores on past
dates, unavailable competitions and missing statistics.

## Historical modeling boundary

Candidate features include points, goals, home/away splits and rolling form
based solely on observations known before cutoff. Rows in a retrospective
archive cannot be used as if they had been observed before the original match.
Keep source, cutoff and feature materialization timestamps distinct. Use
chronological or rolling-origin train and validation folds, with leakage checks
on corrections, delayed publication and same-round dependencies. This task adds
no predictions or betting execution.

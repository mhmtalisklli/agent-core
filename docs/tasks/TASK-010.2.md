# TASK-010.2 — PitchAPI two-season acquisition

The verified Free route stores private source evidence separately from canonical
fixtures and existing prediction versions. The account hard limit is 15,000
requests/day. `AGENTCORE_PITCHAPI_DAILY_REQUESTS` defaults to 12,000, with
100 reservations held back for routine operations. The transport also retains
100 requests at the provider boundary, spaces calls by 120 ms and uses at most
six concurrent connections. All HTTP attempts consume the UTC quota ledger.
No paid endpoint, subscription, archive export, live stream, webhook or
overage route is used.

## Backfill and recurring checks

```sh
.venv/bin/python -m agentcore.local.cli football pitch-bulk
.venv/bin/python -m agentcore.local.cli football pitch-bulk --requests 1800
.venv/bin/python -m agentcore.local.cli football pitch-coverage
```

The initial catalog and twenty season listings cost 22 requests. The catalog
yielded 4,250 finished source matches and 25,500 core match operations, plus
21,250 optional match operations, before unique team and player profiles. These
are planned endpoint attempts, not guarantees of availability. Listing and
match-level aggregate endpoints are used to avoid duplicate per-player,
per-shot or per-event requests. Free bulk file export is unavailable.

The scheduler resumes bounded 220-request slices at :07 and :37 Istanbul time
when the host is running. It refreshes current listings daily and polls matched
imminent lineups at most once per UTC hour. The older season is retained using
its saved listing; local `--refresh` reviews both seasons explicitly. Final
matches and their fields are checkpointed in PostgreSQL. A retry after transport
failure re-enters the queue after the slice, consuming another quota slot.
HTTP 404 is recorded as unavailable for that fixture state. Authorization,
plan and rate limit responses stop the slice. The advisory lock prevents
two concurrent bulk coordinators.

## Data and provenance

The core queue uses match identity/detail, team stats, all player match stats,
lineups, events and shots. Optional aggregate endpoints cover per-half player
lines, advanced teams and players, pass networks and momentum. Team and player
profiles have their own checkpoints. The free API documents no authoritative
season squads, injuries, suspensions, player availability or news feed.
Observed match squads stay inside lineup evidence. Native provider metric keys
and event/shot types are preserved. Confirmed, predicted and unverified lineups
are stored as separate groups. xG coverage requires actual numeric shot xG.
The source endpoints, publication time (null when absent) and local observation
times are preserved. Enriched reads require a timezone-aware as-of cutoff and
an unambiguous canonical match link.

Reconciliation requires unique team pairs, compatible date and observed scores.
Only reviewed name equivalences are used. Current player mapping uses exact
names in a verified club's local squad snapshot and keeps ambiguous identities
unresolved. Provider observations never create or delete canonical fixtures.
The 468 Süper Lig rows have 468 source IDs and 306 unique ordered team pairs.
162 pairs repeat with distinct IDs, a shared date and different kickoff times
(midnight and 18:00 UTC in reviewed examples). Both representations are
retained without selecting one authoritative fixture. Three singleton source
dates also disagree with the canonical date.

[Official API contract](https://pitchapi.dev/openapi.json) |
[Provider terms](https://pitchapi.dev/terms)

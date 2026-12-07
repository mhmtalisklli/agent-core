# TASK-011.1 — Operational readiness and advanced count modeling

## Daily dependency and recovery

The 07:45 Europe/Istanbul workflow durably records fixture refresh, bounded
PitchAPI match/player processing, contextual inventory and integrity review,
in that order. The 08:00 daily workflow reads only the latest same-day
preparation completed by its fixed cutoff. A missing or failed fixture refresh
blocks numerical output for that competition. Partial detail/context coverage
is explicit. The independent audit remains the last node before Master Agent
delivery. The separate 08:08 audit became manual, as the report already has
an audit node. Preparation reports are delivered even when only partial.
Existing acquisition, weekly reporting and legacy source schedules are retained.

A manual `football_prospective_test` workflow anchors a separate 24-hour window
at real execution time. It uses the same typed forecast and independent audit
with immutable records keyed to the workflow run. The daily schedule never
reads a test as its scheduled output. Settlement uses actual verified outcomes,
keeps canceled, abandoned, postponed, rescheduled and pending states explicit,
and excludes quarantined predictions. Corrections enter a new performance
snapshot without changing the original prediction or older snapshots. Where
a fixture appears in multiple windows, the earliest eligible recorded instance
is considered once per report.

## Advanced experiments

`football_advanced_counts` matches PitchAPI observations to canonical
domestic fixtures and compares Poisson mean, negative-binomial mean, and
ridge-regularized log-rate regression. It uses independent category labels,
rejects ambiguous duplicate statistics, and never derives corners, cards,
or shots from goals. Cards presently means yellow card count. First-half
goals use rechecked explicit halftime scores. UEFA totals are excluded from
training while the handling of extra time in the source is unresolved.

The 60/20/20 split uses distinct chronological dates. Regularization strength
is selected on validation. The final test population is common across models.
Venue-specific form, opponent Elo disparity and scoring/defence histories are
built before each target date. The variance-to-mean ratio and negative-binomial
dispersion are computed on train only. Results are retrospective, with a
20-row minimum per split, dataset fingerprint, saved metrics and hypothesis.
The input fingerprint prevents repeating identical experiments. The
player-performance model requires a separately reviewed target and population.
No advanced category was promoted into the daily production model.

## Evidence, source limitations and reconciliation

Rest and fixture congestion are supported when both clubs have a prior
finished fixture with an exact kickoff persisted before cutoff. Referee
and lineup claims need pre-cutoff source availability. The experiment does
not use a post-match referee assignment as a pre-match feature. Managerial
events, rivalry, player availability, suspensions and qualification scenarios
remain constrained by reviewed source availability. [TFF PFDK](https://www.tff.org/default.aspx?pageID=238)
publishes disciplinary pages. Automated ingestion permission remains unverified.
No private claim was sent to an external LLM.

A scoped, local reconciliation pass adds reviewed team aliases while keeping
the date/score constraints. Existing provider IDs and raw snapshots remain
historical evidence. Player links are recomputed from verified current clubs;
there is no fuzzy player merge. Historical UEFA qualification/league phase
mismatches remain separate.

[PitchAPI OpenAPI](https://pitchapi.dev/openapi.json) lists no historical odds
route. [The Odds API](https://the-odds-api.com/historical-odds-data/) requires
a paid plan for historical data. [OddsPortal](https://www.oddsportal.com/terms/)
restricts automated extraction and reuse. These sources remain unconfigured.
The existing historical observation contract and synthetic-only offline
simulation remain operational. There is no live market workflow.

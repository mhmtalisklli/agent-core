# Football data utilization and archived model audit

Use `scripts/audit_football.py` with the existing local runtime. The script saves
an aggregate JSON artifact under `.agentcore` and an append-only PostgreSQL
audit record. It makes no provider requests. The report includes every
competition and season, mapping outcomes, usable raw fields, canonical match
coverage, actual pre-kickoff evidence and independently measured outcomes. The
feature registry links raw fields to their interpretation, use, categories and
coverage. Detailed provider rows, player identifiers and samples stay local.

## PitchAPI endpoint review

The v1.0.0 [OpenAPI specification](https://pitchapi.dev/openapi.json) listed 38
paths on December 7, 2026. This review covers paths, not a claim that all
fields work on every match. Scheduled reads use paired current and previous
season scopes observed on the free account. The provider caps sustained and
live calls separately. [Pricing](https://pitchapi.dev/pricing) and
[terms](https://pitchapi.dev/terms) apply.

| Paths | Research use and acquisition decision |
| --- | --- |
| `/date/{date}`, `/leagues`, `/leagues/{id}`, `/leagues/{id}/matches` | Prefer league/season listings for quotas and identity reconciliation. Date and individual league reads overlap the current job. |
| `/matches/{id}` and its `/stats`, `/events`, `/lineups`, `/shots`, `/players` | Core match records. Match and player definitions remain provider-specific. Keep lineups with the provider's prediction flag separate from confirmed XI. Match xG and shot xG are separately defined. |
| Match `/players/halves`, `/players/{pid}`, `/players/{pid}/halves`, `/players/{pid}/shots`, `/shots/{sid}` | Half-level player data is optional. Prefer match batches over repeating a request for each player or shot. |
| Match `/advanced`, `/advanced/network`, `/advanced/players`, `/advanced/players/{pid}` | Team pressure proxies, territorial/passing grids and player rollups require coverage and metric reviews. Prefer the match-level response over repeated per-player requests. |
| Match `/momentum`, `/h2h`, `/heatmaps` | Momentum analytics are optional. Derive head-to-head comparisons from canonical historical matches. Reserve heatmaps for a defined tactical hypothesis with adequate coverage. |
| Match `/live`, `/live/stream` | In-match data cannot become a pre-match feature for the same match. The paid stream is outside FREE_ONLY. Batch acquisition follows verified completion. |
| `/players/{id}`, `/teams/{id}` | De-duplicated profile reads. Player profiles are not match availability observations. |
| `/exports`, `/exports/datasets`, `/exports/schedules`, `/exports/schedules/{id}`, `/exports/schedules/{id}/run`, `/exports/{id}` | Export and scheduling controls are outside the eligible plan and excluded from acquisition. |
| `/webhook-endpoints`, `/webhook-endpoints/event-types`, `/webhook-endpoints/{id}`, `/webhook-endpoints/{id}/deliveries`, `/webhook-endpoints/{id}/deliveries/{deliveryID}/redeliver`, `/webhook-endpoints/{id}/secret` | Provider delivery/configuration controls are outside the local scheduled HTTP research workflow. |

The specification has no dedicated historical odds, injury, suspension, news
or timestamped player availability endpoint. The presence of a nullable field
or a named endpoint gives no assurance of usable observations. Do not infer
availability from registration or a provider-predicted lineup. Local use
remains subject to any underlying third-party data constraints.

## Evaluation and operation

- Keep independent Poisson as the existing production goal baseline. Re-evaluate
  league mean, alternate venue windows, decay, Dixon–Coles and validation-only
  goal-rate calibration on the same fixtures. Fit up to the prior season,
  validate in that season and test from the current season boundary. Archive
  replay only uses earlier football dates. It does not reconstruct when a
  provider originally published an old result.
- Measure Brier score and log loss separately for the match result, team and
  total goals, both scoring and the documented goal thresholds. Report paired
  week-block uncertainty for log-loss differences. It is descriptive and does
  not correct for all comparisons or repeated team observations.
- Compare count candidates to their own baselines. A deterministic admission
  gate requires disjoint date windows, sufficient labels, log-loss improvement,
  threshold Brier and calibration, and a paired interval favoring the candidate.
  Shadow settlement additionally requires independently audited pre-match
  snapshots and unchanged identities and kickoff times. Only owner approval of
  a successful candidate can activate a count category.
- Record source conflicts and timestamp provenance. Legacy completed PitchAPI
  checkpoints contain the fixture kickoff, while pre-match lineup checkpoints
  contain a separate collection window. Preserve both formats when resuming.
  Batch only the requested field families for fixture analysis.
- Acquire a current PitchAPI listing at most once per three hours in normal
  incremental operation. For a missing primary refresh, the daily run may use
  an explicitly matched, recently refreshed PitchAPI kickoff that agrees with
  the canonical fixture. Missing context alone does not block a goal estimate.
- Archive score-state analysis excludes ambiguous event order and requires
  agreement with the regulation score. The cross/clearance and shot-volume
  experiments lag data across distinct match dates. Report measured associations
  and hold-out failures; neither implies causation or changes the forecast.

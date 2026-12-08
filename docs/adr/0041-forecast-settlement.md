# ADR 0041 — Prospective forecast settlement

Accepted under TASK-017.2.

Evaluate each positively audited pre-match snapshot against the reconciled
fixture observation. Persist the original forecast key, its information
cutoff, model version, exact artifact and category with each evaluation.
Append new evaluation revisions when verified facts change. The existing
settlement lock covers revisions and feedback. Repeated acquisition of the
same observations leaves the evaluations unchanged.

Telegram report receipts identify their owning workflow and exact forecast.
Each delivered page refers to the fixtures shown on that page. An owner
can open the original snapshot from the report filter. Fixture-level
metrics use one observation per fixture, model artifact and category.
Comparative metrics require both forecasts from the same snapshot and
the same observed value.

Regulation-time outcomes use the reconciled score and PitchAPI statistics
for the verified fixture. Sum the two regulation halves when both are
available. Whole-match statistics are eligible in a known league phase
without extra time. The distinction follows the UEFA rules for the
[league phase](https://documents.uefa.com/r/Regulations-of-the-UEFA-Champions-League-2026/27/Article-17-Match-system-league-phase-Online)
and the
[knockout phase](https://documents.uefa.com/r/Regulations-of-the-UEFA-Champions-League-2026/27/Article-21-Knockout-system-extra-time-and-penalty-shoot-outs-Online?section=4801).
Conflicting or missing observations remain pending and carry a reason.
Existing acquisition workers reserve quota for retries on recent matches.
Actual scores, statistics, forecast cutoffs and availability retain their
separate provenance.

Count errors use predicted minus observed. Central intervals target 90%
probability and may have greater model mass because counts are discrete.
Report observed interval coverage alongside error and calibration metrics.
Compute threshold metrics from original event probabilities or pinned
distribution parameters. Approximate or incomplete observations stay out
of the corresponding score.

The existing readiness check consumes the rolling 30-day prospective
diagnostics. Persistent errors with at least 20 independent fixtures on
three matchdays can prioritize controlled investigations in the existing
research queue. The scoring evidence and metrics remain local. The cloud
request includes only the research question and public test definitions.
Existing chronological training, validation and promotion gates apply.

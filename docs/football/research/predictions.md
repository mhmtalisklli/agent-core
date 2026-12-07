# Prediction contracts, versioning and audit

The immutable `football.research` ledger (migration 0009) holds feature
snapshots and manifests, versioned evaluation reports, reconciliation evidence,
predictions and audits. The database runtime role has SELECT and INSERT only.
A predictable storage key covers fixture, model, UTC creation date and fixture
revision. A correction appends evidence and does not overwrite the prior run.

The target is regulation home win, draw or away win. For independent observations,
extra time and penalties stay separate. Review ambiguous UEFA stages before
training on them. The prospective baseline publishes a normalized three-way
probability, score grid, uncertainty, training dates and snapshot only when
there is an exact future UTC kickoff and sufficient venue form. Otherwise it
records an abstention. Prospective probabilities use the causal Poisson
baseline. Prospective calibration and outcome quality have no measured result
until those matches are played and evaluated.

The deterministic audit rejects post-cutoff evidence, inconsistent fixture
identity, late prediction, malformed probability or score distributions and
missing model evidence. It verifies referenced observations against the stored
cutoff. A synthetic future availability timestamp is explicitly injected into a
copy and rejected. The audit never edits a prediction.

Commands include `/footballcoverage`, `/footballmodels`,
`/backtest eng_pl 2021-07-01 2026-06-30`, `/modeltrain` with the same three
arguments, `/backtestresults`, `/footballresearch`, and `/predictionaudit`.
The in-app bot resolves commands only for the paired operator. The ordinary
run report command retrieves detailed artifacts.

The optional Gemini and Groq analysis routes receive strictly bounded CC0
public source data and only select a reviewed explanation theme. No prediction,
customer data, persisted run payload, credentials or conversation is sent in a
model request. Analysis cannot modify statistical probabilities.

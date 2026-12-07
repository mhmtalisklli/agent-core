# Multi-factor football research

The existing 08:00 Istanbul workflow creates a `FactorVector` and an independent
evaluation record for every fixture it evaluates. It also persists any
research-only challenger outputs and the exact model inputs and missingness
flags. The normal Telegram summary uses the approved goal and count models.
Full research evidence remains local. The older prediction and audit formats
continue to work.

## Training and evidence

The shared rolling state reads earlier canonical results and separately
reconciled provider observations. It includes short and long form, Elo and
similar-rival form, shrunk team rates, adjusted shooting and conceding proxies,
possession, verified lineup continuity, historical minutes and xG per minute,
observed coach continuity, and matched shot/event histories. Recency weights
have a 28-day half-life in a window of up to twelve appearances. Feature
availability uses actual local retrieval. Archival inference may use a prior
match as reconstructed from a modern source capture and is labeled separately.
Fixture cutoffs for live inference enforce both event time and retrieval time.

Player IDs use within-source, verified club context. Position slots are stored
as native positions. Player absence and lineup predictions remain scenarios
until supported by an appropriate independent target and calibration. The
historical participation comparison explicitly measures a last-lineup baseline
and a smoothed start frequency on the same held-out known lineups. The league
points context is provisional and does not imply eligibility or elimination.
Referee history requires a verified pre-match assignment. Model inputs do not
encode missing injuries as availability.

Each count category has separate targets and feature rules. Regularized
log-link models include shared coefficients and shrunk league intercepts.
Standardization and eligible columns are fitted on training observations only.
Validation selects the penalty/model family, and the later period is scored
without refitting. Per-league reports include leave-one-league-out transfer
checks. Ablations refit with one feature family removed. Comparisons include
log loss, count error, threshold Brier score and calibration. Week-block
intervals describe sampling uncertainty. A one-sided weekly sign test with a
family-wise adjustment is additionally required for new multi-factor candidates
to enter the existing count shadow and approval pathway. No production goal
model is automatically replaced.

## Data and runtime

PitchAPI keeps its existing per-attempt accounting. Acquisition interleaves
new statistics and missing companion fields on linked matches. A duplicate
schedule can be resolved by a single exact kickoff confirmed independently of
PitchAPI. Otherwise it remains unmatched. The archived Turkish result repair
requires pre-existing canonical fixture identity plus matching completed native
listing and detail records with compatible teams, date, round and score. Acts
are append-only database updates and make no provider requests. UEFA Europa
League qualifiers are kept separate from league and knockout rounds.

Cloud review only uses the allowed public evidence projection. The model
router preserves part of the current daily token allowance and the last
provider slot for approved public football research, subject to the existing
hard ceilings. Development evaluations have a stricter admission ceiling.
Provider quotas and FREE_ONLY still apply, including after timeout or unknown
token use. The statistics and the fixture audit execute independently of cloud
availability.

Run `scripts/evaluate_football_factors.py` from the repo root against the local
runtime to save a private JSON comparison. It trains in-process on the existing
database and does not fetch provider data. The existing advanced-category job
runs the same study after relevant evidence changes. Settlement tracks the first
audited forecast per model dataset and fixture separately from production.

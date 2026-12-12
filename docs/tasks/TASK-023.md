# TASK-023 Football calendar pressure and model lifecycle

## Evidence and experiment

Calendar features use team identity across the monitored domestic competitions and UEFA
competitions. Identity normalization uses the reviewed name aliases, unique domestic
identity and available country codes. Ambiguous links are omitted. Known match dates,
kickoff times and publication/retrieval times retain their original precision. A
recorded next UEFA fixture must be known before the cutoff, with postponed and later
rescheduled versions filtered as of that cutoff. Calendar workload is a lower bound
over recorded fixtures. Hours measure kickoff-to-kickoff spacing. A date alone
supports calendar-day features. Player minutes or rotation guesses never become
numeric exposures without verified inputs.

The archive experiment admits only clean, field-level OpenFootball records from
the CC0 datasets. It reconstructs historical form chronologically, requires a full
intervening day for date-only past results, and uses pre-cutoff revisions for
upcoming events. The historical archive is a retrospective reconstruction. It
cannot certify public data availability on an old date without an observation
record. The fixed comparison shares form inputs, offsets, regularization and
chronological populations. Only the calendar features differ. The separately
fitted prospective artifact is sealed before its next future fixture, and its
holdout statistics are never used as independent promotion evidence. The slope
intervals are five chronological delete-block jackknife estimates. They describe
coefficient stability, with confounding from strength, quality of opposition and
competition selection still possible.

Eligible live canonical evidence can yield a local research forecast when
permanent-source operating coverage is unavailable. These frozen forecasts are
excluded from the production admission population. Domestic calendar results,
source rights and label quality must be verified independently before collecting
production-eligible forecasts. In particular the existing StatPal trial permits
local training under the configured trial conditions, with trial-limited raw
retention and no verified ongoing derived-feature or model rights. Its data and
artifacts cannot be used for automatic promotion. The configured local StatPal
deadline and separate PitchAPI schedules are left in place.

The goals family derives match result, BTTS, full-time and team totals from the
same joint score law. A conditional allocation of each team's goals gives the
first and second halves. Corners require both component intensities, and shots
require both component intensities and valid on-target fractions. Cards and fouls
are independently governed. The current durable dataset supplies the goal family
only. Counts require an ongoing licensed, definition-compatible input set before
production consideration. International travel, extra time, rotation, workload
by player, derby, elimination and managerial effects remain hypotheses when the
point-in-time evidence cannot support an estimate.

## Prospective operation

The existing advanced readiness schedule runs archive admission, settlement,
new-material checks and model monitoring. The normal daily research route freezes
candidate and actual incumbent predictions together. Only records with a positive
independent daily audit enter the paired assessment. Require strict pre-kickoff
freeze, same canonical fixture and kickoff, consistent regulation outcomes,
independent sources and compatible category labels. Reused or conflicting
fixtures, changed kickoffs, invalid distributions and mixed incumbents do not
qualify.

One frozen cohort is evaluated once per exact weight set and family, after a
42-day window and four-day verification buffer. Rare red-card labels use a longer
window. Minimum sample sizes range from 60 to 180 and require at least ten match
dates, five weeks and two competitions with support. Apply coverage, bias,
calibration, component-level regression and competition/date stability gates.
Test practical improvement in paired log loss with week-block intervals and
allocate the error budget across families, family metrics and sequential windows.
Technical integrity failures fall back immediately. Statistical rollback requires
independent later windows, minimum matched support and a larger loss margin.
A 28-day cooldown prevents rapid cycling.

Artifact and weight fingerprints, candidate/rollback references, evidence and
state transitions are append-only. The transaction-scoped PostgreSQL lock
serializes changes of the active family and the emergency flag. The same
transaction records the lifecycle notification for delivery by Master Agent via
the existing authorized Telegram outbox. A normal rejection appears in the
learning dashboard and never generates a notification. The immutable original
forecasts are untouched.

Use the existing learning dashboard at `/#performance?view=learning` or
`.venv/bin/python -m agentcore.local.cli football promotion status` to inspect
active and historical states. The local `football promotion pause` and
`football promotion resume` commands require macOS owner authentication.
Pausing blocks promotions while keeping safety monitoring and fallback active.

## Upstream references

- [OpenFootball league data and CC0 dedication](https://github.com/openfootball/football.json)
- [OpenFootball UEFA competition data and CC0 dedication](https://github.com/openfootball/champions-league)
- [Fixture-congestion systematic review](https://pubmed.ncbi.nlm.nih.gov/33068272/)

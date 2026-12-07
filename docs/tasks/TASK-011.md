# TASK-011 — Autonomous football research

The daily research window is 08:00 to 08:00 Europe/Istanbul, half open.
The configurable football schedule refreshes source fixtures at 07:45 and
runs research at 08:00. The occurrence's scheduled date anchors retries.
A late invocation uses the same 08:00 evidence cutoff and abstains on
events that have already started. The immutable day key makes restart
recovery idempotent. Date-only fixtures are disclosed as candidates with
unknown kickoff rather than inserted into the exact time window.

The daily workflow has two permission-separated agents. The first materializes
the point-in-time feature snapshot, typed context and distributions. The second
verifies identities, source availability, projection mathematics and cutoff
behavior, appends audit evidence and excludes quarantined rows from the report.
Only the existing Master Agent, outbox and authorized report attachment path
deliver the result. An independent audit can also run again separately.

## Models and factors

`daily-goal-grid-v1` projects the existing deterministic Poisson score grid
onto regulation-time result, home goals, away goals, total goals and both
teams scoring. Each projection is settled and measured independently.
The home and away grid is an independence baseline. Derived outcomes are
jointly dependent because they share the same score. Existing forecasting
and evaluation versions are preserved.

`football-context-v1` declares statistical, squad, motivation, tactical and
environmental factors. Form, venue form, scoring and Elo have typed point-in-
time evidence. Confirmed starting lineups, formation, stadium and referee
can be included when matched PitchAPI observations were stored before cutoff.
Missing indicators cover all other factors. No coefficient is assigned to
contextual claims. Conflicting evidence is preserved, unsupported claims are
flagged, and records use reviewed local source routes without cloud inference.
Corners, cards, shots, player performance and half-specific predictions remain
unavailable pending independent historical label and validation work.

## Performance and controlled improvement

Daily, weekly and monthly reports use the same settlement operation; cumulative
reporting is available through its typed period input. It joins only actually
recorded pre-kickoff probabilities to later normal-time results. Immutable
snapshots retain Brier, log loss, confidence calibration, descriptive Wilson
intervals, abstention, sample size and fixture-level outcome evidence.

The registered monthly challenger compares a fixed Poisson baseline with a
validation-selected temperature using chronological, common train/validation/
test windows. Only unmerged OpenFootball material from prior seasons enters
this retrospective experiment. The minimum sample size is 30 in each window.
Input fingerprint and experiment version cache the decision including losses,
so the same experiment is not repeatedly fitted. There is no automatic
promotion or arbitrary code execution. The existing production model remains
the rollback baseline. Prospective shadow evidence is still needed before any
promotion review.

## Historical market review

[Football-Data.co.uk](https://football-data.co.uk/contact.php) puts frequency
and research-use restrictions on its archive. Its closing values do not
establish exact pre-match timestamps across the requested competitions.
[Betfair Historical Data](https://historicdata.betfair.com/files/Betfair-Historical-Data-Feed-Specification.pdf)
provides timestamped feed tiers with limited free coverage, account and
jurisdiction constraints. Full permitted local storage, financial eligibility,
and all-competition coverage were not verified. No historical market feed was
activated. The provider-independent contract retains scope, source, license
and timestamp precision and permits descriptive comparison of already
historical pre-kickoff observations. Inverse decimal values are market-implied.

The offline accounting evaluation uses 2,000 joint synthetic observations at
seed 1101 with fixed, virtual scenario units. It records net result, drawdown,
volatility and negative frequency. It does not use live observations or
interface with financial systems. No economic forecast is inferred.

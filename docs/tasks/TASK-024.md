# TASK-024 — Autonomous intelligence unblocking

## Data rights reviewed on 2026-12-12

| Source | Local storage and historical analysis | Training and derived features | Retaining features and weights for inference after access ends | Publication and redistribution | Price and scope |
| --- | --- | --- | --- | --- | --- |
| OpenFootball | CC0 for the reviewed archive repositories | Yes on the CC0 records | Yes | CC0 data may be reused. Third-party marks and other rights are separate | Free, no key. Mixed fixture dates and score coverage. |
| PitchAPI | Its current terms permit unrestricted use of returned data, including research and internal tools | Permitted derivative works. Admit reviewed numeric statistics and verified schedule fields | Published terms have no derivative-use limit or plan-based retention deadline. Terms version and upstream rights are tracked | Provider permits redistribution. AgentCore keeps source data and images out of the public repository. Third-party rights still apply | Free €0, 77 competitions, current and previous season, 15,000/day and 600/min. Pro €4.99/month plus VAT, back to 2021 and 2,400/min. Data €9.99/month plus VAT adds 25 bulk exports/day and seven-day export-link retention. |
| OpenLigaDB | Internal use and storage under ODbL 1.0 | Yes. OpenLigaDB distinguishes models and forecasts from redistributed databases | ODbL grants already received survive changes to API access | Attribution and ODbL share-alike apply when publishing a modified database. Excludes logos and externally linked images | Free, no key. 60/min per IP. The local shared cap is six/day and the reviewed cup normally checks twice per day. |
| StatPal | Local configured acquisition and storage during the trial for authorized operations | Local trial training allowed under the recorded owner and provider scope | Permanent derived-feature and trained-model retention are unverified. Keep trial artifacts outside durable promotion | Systematic collection and reuse depend on the written terms and account evidence. No publication configured | Configured end 2026-12-22 11:47:47 Europe/Istanbul. Published Total Sports plan USD 129/month, 14-day trial, 300,000/day and 12 GB/day. Local trial limits are 5,000 requests and 500 MB/day. |
| Football-Data.org | Approved application access subject to plan and attribution | A sold ML package is advertised. Permanent train/retain rights for the deployed account were not established | Section 9.1 restricts continuing to reference API data on the service after cancellation. No durable model admission | Attribution required for covered use. Redistribution, logos and reuse after cancellation need separate appropriate rights | Free 12 competitions and 10/min with delayed data. ML Pack Light €29/month, ten seasons and 20/min. Free + Deep Data €29/month and 30/min. |
| Football Charts and other existing adapters | Keep each currently authorized operational scope and original storage rules | Unable to verify blanket permanent training rights | No durable model admission without verifiable terms or per-field provenance | Original terms apply | Existing plans and API limits are used. No purchase or quota increase was made. |

Official terms and implementation references are available from [OpenFootball](https://github.com/openfootball/football.json), [OpenFootball UEFA archives](https://github.com/openfootball/champions-league), [PitchAPI terms dated 11 December 2026](https://pitchapi.dev/terms), [PitchAPI pricing](https://pitchapi.dev/pricing), [OpenLigaDB license](https://openligadb.de/en/license), [OpenLigaDB API](https://api.openligadb.de/index.html), [StatPal terms](https://statpal.io/tos/), [StatPal pricing](https://statpal.io/#pricing), [Football-Data.org terms](https://www.football-data.org/client/register) and [Football-Data.org pricing](https://www.football-data.org/pricing).

## Forecast eligibility

The previous gate only admitted OpenFootball, even when a canonical OpenFootball fixture was
subsequently supplemented by another source. The upcoming fixtures relied on Football-Data.org,
Football Charts or OpenLigaDB for their current status and timing. Where a canonical record had
mixed provenance, the corroborating provider could not grant rights for unrelated fields. Neither
a non-null kickoff nor a nominally licensed provider was sufficient.

Use the existing one-to-one PitchAPI mapping, competition, season, oriented team IDs and exact
kickoff. Reject conflicting scores and mismatched timestamps at field level. Count labels require
a recorded post-match observation, known regulation scope and consistency across the reported
halves and total. Shots on target must be subsets of shots for each side. Expired or mismatched
provenance and incomplete model families are rejected. Permanent sources supplied 15,417
eligible fixtures in the first scan of 16,223 canonical fixtures. The scan had 4,719 verified
PitchAPI matches and skipped 884 conflicting PitchAPI mappings or observations. The old cohort's
31 ineligible freezes and its original audit remain inspectable.

| Research lane | Integration |
| --- | --- |
| Multi-factor adaptive v4 | Incumbent. Daily snapshots supply its actual result and count distributions. |
| Rolling window | Refit a 365-day variant on durable records and measure on an untouched later sample. |
| TASK-022 result calibration | Refit shrunk outcome weights on an independent calibration slice. Apply the weights to the shared score grid to preserve the whole goals family. |
| TASK-022.1 coherent calibration | Fit no-halves terms on the joint goal support. Reweight the whole grid and derive both halves from it. |
| Unified joint and shot conversion | Refit complete regulation-time count families with Poisson or negative binomial heads. Refit conditional on-target counts, including beta-binomial dispersion where supported. Trial-dependent original weights remain subject to their retention limit. |
| Advanced counts | Fit complete corner, card, shot and foul families with chronological validation and record verified prospective outcomes. |
| Factor discovery | Reuse declarative relationships only when both operands exist on enough durable records. Recompute thresholds locally. |
| Future contextual methods | Register a verified dataset, rights, family, weights and held-out receipt. The existing lifecycle owns sealed comparisons, activation and rollback. |

Each family can have one open admission cohort. Eligible alternatives wait for the next
cohort. A change of active comparator during an evaluation prevents an unsupported promotion.
A shadow test records the observation date, original incumbent, model version and category
results. Outcome receipts can score a candidate independently when no complete incumbent
forecast exists. Paired promotion still requires a verified comparable incumbent.

## Calendar and player evidence

The current PitchAPI archive contains published future Champions League and Europa League
kickoffs, changes and completed-state revisions. The OpenLigaDB DFB Pokal source records
community observations. At the first check it supplied 56 completed fixtures and no future
round. Other domestic cup coverage is unverified. Genuine pre-kickoff timing uses saved
observations and earlier visible revisions. A reconstructed historical calendar-day gap remains
an archive measurement.

Matchday squad scope is the confirmed team sheet, including the bench where present. Compare
two confirmed XIs for the same verified PitchAPI team ID to count actual selection changes.
Keep previous player minutes from the archived completed match, including its source
timestamp. The numeric model still uses date-based recovery and eligible calendar features.
Season-wide availability, injury explanations and the effects of changes need additional
verified independent data.

Player and calendar formats are documented by [PitchAPI player stats](https://pitchapi.dev/docs/player-stats),
[PitchAPI lineups](https://pitchapi.dev/docs/lineups) and the [OpenLigaDB competition catalog](https://www.openligadb.de/Leagues?season=2026).

## Standing expert review

`premium standing-plan` reads current OpenRouter metadata and writes a protected proposal.
`premium standing-approve <plan-id>` requires the local macOS owner and the matching phrase.
The UTC daily budget resets at midnight, or 03:00 in Istanbul. The purpose, key binding,
provider endpoint, version, approved prices and consent expiry are checked during review.
The scheduled worker uses the existing reserved-versus-actual financial ledger. A new
standing review runs only after the free queue has recorded a qualifying quality failure.
The response must cite only supplied reference labels and contain an actionable test.
The method is retained as an experiment proposal.

The candidate endpoint is OpenAI GPT-6.2 Sol through OpenRouter. At verification it quoted
USD 2 per million input tokens and USD 10 per million combined output/reasoning tokens.
Reserve for the input cache-write ceiling of USD 2.50 per million and a 15% surcharge.
The endpoint advertises safety retention. Outbound evidence contains generic methodology
text only. Its separate provider key has a non-resetting USD 6 ceiling. List live authorization,
completed paid reviews and expenditure independently from mocked dispatch results.

See [the OpenRouter model endpoint](https://openrouter.ai/openai/gpt-6.2-sol-20261117),
[provider routing parameters](https://openrouter.ai/docs/guides/routing/provider-selection),
[API key limits](https://openrouter.ai/docs/api/api-reference/api-keys/get-current-api-key) and
[the safety retention policy](https://openrouter.ai/blog/announcements/introducing-safety-retention/).

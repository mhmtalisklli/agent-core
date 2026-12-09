# TASK-020.1 — Modern StatPal acquisition and temporal research

## Operating scope

The StatPal catalog starts at 2020–21 by default. The configuration runs through the
active season across all ten enabled competitions. The planner excludes historical
season tokens outside this range and keeps ambiguous matches out of the canonical
ledger. It can collect source-side upcoming evidence before a canonical match is linked.
Only correctly linked, in-time confirmed lineups with derivative rights can enter
the existing prospective specialist context.

Current fixtures lead the queue, then upcoming evidence, availability, current
statistics, previous-season details and the older seasons in descending order.
League/day responses supply detailed match, player and referee data. Team, player
and coach profiles refresh weekly. The queue indexes actual nonempty fields in
approved responses, including team-level xG where present. News-like storylines
remain provider interpretation. Weather and projected lineups remain estimates.
Provider predictions and odds are excluded. Functional coverage for pressing,
tracking data and historical news is still to be established.

Workers reserve the bounded response size atomically, charge actual compressed
transfer, honor provider cooldown and shrink concurrency on slow batches.
Response contents and their checkpoints are committed together in PostgreSQL.
The latest checkpoint identifies the current snapshot even if an older content
revision returns. The Data Center reports catalogue listings, unique observed
coverage, recent backlog, usage and database bytes. Database indexes and experiments
derived from licensed material follow the applicable observation retention.
Training depends on separate rights confirmation. Models are never promoted by these
experiments. Raw or derived StatPal contents are kept out of general research exports.

## Local stop and account evidence

The owner selected a 13-day operating window, anchored to the first recorded
local credential onboarding on 9 December 2026. The local cutoff is 22 December
at 12:02:47 in Istanbul with a 15-minute acquisition buffer. The provider's
subscription end remains unknown. Recording this cutoff does not grant financial
or storage eligibility and does not change provider renewal.

The welcome message describes a 14-day trial and 129 USD monthly pricing. The
public plan publishes 300,000 requests and 12 GB daily for Total Sports and sells
additional capacity separately. The provider's terms require written permission
for systematic retrieval into a database. The owner subsequently reported obtaining
StatPal permission and explicitly accepted potential charges on football data reads.
Bulk acquisition began under that authorization and trial-period local retention.
The account's exact limits, reset timezone and billed cost remain unconfirmed.
The host enforces separate conservative request and transfer limits. Training
requires separate permission. Subscription cancellation remains with the owner.

- [StatPal pricing and cancellation](https://statpal.io/#pricing)
- [Terms of Service](https://statpal.io/tos/)
- [Official API documentation](https://statpal.io/docs/)

The host-only commands update and check the separate operational cutoff:

```sh
.venv/bin/python -m agentcore.local.cli football statpal cutoff 2026-12-22T12:02:47+03:00
.venv/bin/python -m agentcore.local.cli football statpal status
```

Account evidence can subsequently be recorded with the protected configuration
described in [ADR 0046](../adr/0046-statpal-trial-evidence.md). The local cutoff
applies regardless of the provider date recorded in that profile.

## Experiments on existing authorized data

The 9 December chronological replay used 13,991 regulation fixtures and 86,932
category observations across ten competitions between 6 August 2021 and 8 December
2026. It compared expanding history, 365- and 730-day windows, 120- and 365-day
half-lives, competition-season shrinkage, a guarded shift detector and partial
pooling across competitions. Each target uses its own observed date coverage and
the same held-out fixtures across methods. Earlier months determine the method.
Monthly evaluation respects the archive's observed results and represents a
historical replay with simulated pre-match availability of previous outcomes.

| Target | Held-out fixtures | Expanding log loss | Validation-selected log loss |
| --- | ---: | ---: | ---: |
| Total goals | 4,714 | 1.908244 | 1.905933 |
| First-half goals | 4,111 | 1.433953 | 1.433741 |
| Corners | 1,159 | 2.651190 | 2.650590 |
| Yellow cards | 1,158 | 2.075764 | 2.073529 |
| Red cards | 1,159 | 0.479226 | 0.478194 |
| Shots | 1,158 | 3.367662 | 3.325346 |
| Shots on target | 1,159 | 2.631272 | 2.619817 |

The 120-day shot experiment had the largest log-loss reduction, while its
threshold probability averaged 8.74 percentage points below the observed rate.
The Premier League averaged 2.82 goals per match in 2021–22, 3.28 in 2023–24 and
2.75 in 2025–26. Its average home-minus-away scoring difference in those seasons
was 0.21, 0.32 and 0.30. These are season-level associations. The archive lacks
the 2020–21 cohort and comparable match-level VAR, attendance and pressing
observations for causal attribution. The candidate shifts warrant separate tests
of competition stage, sample selection and calibration.

The documented dates for spectator restrictions, the five-substitution rule and
UEFA formats are useful for future comparisons with eligible evidence. Premier
League VAR began before the configured window. The effective usage and detection
definitions must be checked per competition before interpreting these effects.

- [Premier League attendance during COVID-19](https://www.premierleague.com/en/news/1682374)
- [Premier League introduction of VAR](https://www.premierleague.com/en/news/1747764)
- [IFAB 2022 amendments](https://downloads.theifab.com/downloads/circular-25?l=en)
- [UEFA club competition decisions](https://annualreport.uefa.com/2020-21/en/static/_content/UefaAnnualReport202021_ENGLR.pdf#page=47)

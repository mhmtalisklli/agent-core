# Feature dictionary and historical replay

`form-v1` is deterministic. Its fixture identity, competition, season,
cutoff, availability watermark, missing flags, contributing fixture IDs and
ordered state hash are serialized before hashing the snapshot.

| Feature | Definition |
| --- | --- |
| Venue goals for/against | Mean goals in up to six trailing home games for the home team and away games for the away team. |
| Venue form | Points per game over the same observations, using 3/1/0. |
| Strength | Sequential Elo from 1500 with K=20 and home adjustment 55. Updates use prior dated results. |
| Competition scoring | Cumulative home and away goal rates with ten prior pseudo-games at 1.5 and 1.2 goals. |
| Missingness | True unknowns remain null. Model-specific fallback rates and zero-centered encoded point differences are marked by the form indicator. |
| Rest, injuries and xG | Omitted pending exact historical timing and approved provenance. |

## Final archive simulation

A UTC midnight boundary is used for each source date. The day's feature rows
are emitted before any result from that day enters state. A stored retrieval
timestamp later than the historical fixture is expected and explicitly reported
in archive mode. The default experiment excludes the current incomplete
season and uses only unmerged CC0 OpenFootball observations. Missing results
and ambiguous cup score semantics are excluded. The immutable source revisions
and source-ordered dataset hash make re-materialization reviewable.

## Strict prospective data

Read revisions with observed time no later than the actual cutoff. Recheck the
candidate record under the same PostgreSQL advisory lock used for ingestion
before committing research records. Models only see earlier calendar days and
known results. Secure authenticated corroboration is not sent to external
language models. Prospective outputs with unverified kickoff or thin venue
form abstain. A report records the snapshot even when no probabilities are
published. A later fixture revision can create a new record without editing its
predecessor.

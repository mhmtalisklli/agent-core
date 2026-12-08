# ADR 0036 — Source reconciliation and broader football research

Status accepted in TASK-015 as authorized by the owner.

## Canonical state and settlement

Reconcile kickoff, date, status and each score at the field level. Preserve the
observed sources and timestamps when a partial refresh carries old values
forward. Keep incompatible observations for review. A verified reschedule or
correction requires compatible identities and newer authoritative evidence. A
recovery uses the reviewed observation interval and checks that the canonical
version has not changed between review and write.

Before accepting a PitchAPI outcome, match the canonical fixture to completed
listing and detail records and check the competition scope, teams, kickoff
and regulation score. Preserve the first eligible audited forecast and its
original cutoff. Forecast and experiment outcomes have separate immutable
identities. When a provably earlier compatible forecast is identified for the
same verified outcome, append a correction to its forecast link while retaining
the original settlement receipt. Accept legacy audits only within the verified
execution window of their own original workflow. Fixture refresh and PitchAPI
acquisition can settle results while the daily schedule continues to summarize
persisted outcomes.

## Scheduling and communication

Allow preparation to catch up before the original 08:00 Istanbul cutoff.
Retry an interrupted PitchAPI occurrence with bounded attempts. Treat a saved
successful step as completed if a scheduler deadline raced its acknowledgement.
An occurrence can resume from persisted listings, mappings and detail receipts.
The local host must be awake to execute jobs or poll Telegram.

Send each fixture once in an ordered, length-bounded digest. Keep evidence,
probability distributions and technical detail available on demand. A pending
page can retry before the next page in that conversation and correlation.

## Factors and model evaluation

Derive past opponent difficulty and workload from time-bounded team and player
evidence. Use only schedule observations known at the cutoff for the future
calendar and capture previous opponent ratings before updating them. Minutes
and event counts measure exposure. Use source-native physical tracking when
its availability and definitions can be verified.

Version league rules by season. Record point and goal-difference bounds,
potential team dependencies and verified tie aggregates. Require sufficient
fixtures and tie information for claims of certainty. The UEFA league-phase
rules come from the [Champions League regulations](https://documents.uefa.com/r/Regulations-of-the-UEFA-Champions-League-2026/27/Article-17-Match-system-league-phase-Online)
and [Europa League regulations](https://documents.uefa.com/r/Regulations-of-the-UEFA-Europa-League-2026/27/Article-17-Match-system-league-phase-Online).
The domestic rule registry uses verified season boundaries and a conservative
bound when the standings or relevant tie-break calculation are incomplete.

Evaluate expanded and existing factors on the same chronological holdout.
Persist coverage and ablation results, including rejected hypotheses. Use one
goal family for coherent combined and marginal expected counts. Retain
independent category targets and disclose when reconciliation rescales the
separately fitted corner counts. Material changes in coverage reopen the
existing research experiment. Statistical validation, shadow evidence and
owner approval continue to control activation.

Cloud interpretation uses only verified shareable evidence under FREE_ONLY.
Internal evidence can use the local model for candidate hypotheses and review
focus. Stored facts and deterministic statistical calculations govern research
claims. Keep historical market observation checks and event-dependence
analysis offline and separate from production forecasts.

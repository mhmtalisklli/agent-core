# ADR 0045 — Focused premium statistical reviews

TASK-019.2 uses a separate locally authenticated grant. The original TASK-019 plan, receipts and
validated result remain intact. Ordinary routing is FREE_ONLY. The existing provider key cap,
reserved credits, UTC-day cap, emergency stop and append-only worker permissions apply.

## Prior failures

OpenRouter request metadata and PostgreSQL receipts agree on the charged amounts. Use the native
provider token counters for the split below. OpenRouter's normalized token counters use a
different tokenization.

| Review | Input | Total completion | Reasoning | Visible completion | Provider finish | Cost |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Gemini 4 Neon statistics | 1254 | 8192 | 5714 | 2478 | `length` / `MAX_TOKENS` | USD 0.126642 |
| Claude Opus 5.5 critique | 1523 | 4061 | 1047 | 3014 | `stop` / `end_turn` | USD 0.087312 |

The old wire used `effort: high` and one combined cap. Its bookkeeping split was not sent as a
separate provider control. Gemini consumed about 70 percent of that cap in reasoning, leaving
2478 visible tokens for a summary, an open-length array of seven-field findings and unresolved
items. It reached the completion cap exactly. Claude had 2083 tokens of combined headroom at
normal stop. It returned displayable content to the parser and was rejected during review
validation. The historical receipt cannot distinguish the review contract from evidence-reference
failure. The wire schema did not encode all local length, cardinality and citation requirements.
Both exact routes advertised structured output. Their capability flags do not establish response
conformance to AgentCore's additional local requirements.

Only validated reviews were retained by the first program. The provider content lookup returned
404 for both failed calls and the workspace log details showed that I/O logging was off. No
findings were recovered from these two calls. The earlier architecture review remains available.

## Continuation controls

Four focused statistical work orders cover shot-count distributions, competition effects on
discipline, incremental player contributions, and rolling discovery and learning. The separate
critique receives the accepted architecture evidence plus four bounded method-and-test summaries.
It cannot dispatch before all four reviews are validated and receipts are settled. A terminal
failure cannot trigger a retry or be represented as validated evidence.

The contracts permit one flat, bounded finding with constrained evidence identifiers and local
length, scope and citation validation. The wire uses the subset shared by reviewed native
structured-output APIs. Low-effort routes enforce a combined completion budget and record the
actual visible and reasoning allocation when reported. Their planned split is headroom, as
provider effort is not an exact token cap. The selected Bedrock route advertises explicit reasoning
budget support. It receives a 1536-token reasoning limit within a 4096-token combined cap.
Price reservations include cache pricing, conservative input framing and a surcharge allowance.

The local CLI keeps requests within the authenticated plan and checks model revision, endpoint,
price and key, then reserves against both the session and shared UTC-day ledgers. It writes
non-sensitive finisher, metering and validation details. Rejected visible text, when available, is
kept only in the protected local quarantine. It cannot enter knowledge storage or automatic
model context. Reasoning text is excluded. Regular services never get the premium credential.
The local recovery operation can append a separately validated result from a complete quarantined
response with a known, narrowly bounded prose-length failure. It checks the settled receipt,
preserves the rejection and makes no inference request. New rejected replies carry a digest in
their receipt. The sole legacy recovery used the private file that predated that binding.

The independent before/after corpus has 32 locked synthetic scenarios. Local evaluation separately
scores tool selection and rendered facts, research method and comparator, correct handling of
measured and unmeasured pairs, latency and tokens. Smoke fixtures are separate from that corpus.
Adoption decisions require accepted review evidence, an explicit comparison and reproducible
runtime or statistical tests. A controlled historical experiment does not by itself authorize
prospective promotion.

## Settled continuation

OpenRouter and the local ledger agreed on USD 0.060353 for five requests and USD 0.371163
across both programs. The continuation closed with zero outstanding reservations. Every review
finished normally. The competition review's method was 257 characters against a 220-character
limit. The independent review's contradiction was 260 characters against a 250-character limit.
Both were valid JSON and passed the remaining evidence and shape checks on local recovery. The
recovery preserved all their original visible wording and their existing financial receipts.

The independent review identified the lack of a prospective comparison in the evidence package.
Its suggestion is to freeze the stronger and naive count references at the same information cutoff
and measure them on identical, preregistered future fixtures. The earlier synthetic exercise
measured agent decisions. It did not measure football forecasting quality. The compact independent
package contained four separately reviewed method summaries and the accepted architecture record.

## Research application

- Retrospective total-shot trials now compare a shared lognormal tempo multiplier, its mean-matched
  Poisson control, and a mean-preserving mixture against a Poisson reference selected on earlier
  validation. Dispersion parameters use only the earlier training labels in each block. The
  uncentered and mean-matched arms have the same expected count. The historical candidate remains
  outside the production model lifecycle.
- The 2026-12-09 replay found 3,594 fixtures with compatible shot labels. It scored 1,071 later
  fixtures across nine competitions on identical populations. The Europa League had insufficient
  history for a test fold. Weighted log loss was 3.350541 for the selected reference, 3.341740
  for the mean-shift control, 3.302340 for the mean-preserving mixture, and 3.290589 for the shared
  tempo mixture. The shared tempo arm reduced mean count bias from -1.605903 to -1.450640 but
  worsened threshold Brier from 0.394477 to 0.398616. This is an exploratory chronological replay.
  The scores do not establish prospective calibration or a universal competition effect.
- The diagnostics use the measured comparison catalog and distinguish changes in expected count
  from dispersion, missingness from genuine zeros, and additional pre-match evidence from fit.
  Research records retain which control was used. The external free-agent request can contain
  method descriptions. Restricted observations, fixtures and numerical comparisons stay local.
  The live free Groq review selected the shared tempo versus the mean-matched Poisson and
  linked both measurements from the same La Liga replay at USD 0.
- Discipline transport remains a hypothesis. A hierarchical negative binomial would require
  harmonized regulation labels, verified pre-match referee coverage, held-out competitions,
  chronological calibration and a separate rare-red-card check. The player-availability
  interaction also remains a hypothesis. Require timestamped pre-cutoff availability and
  participation evidence, a team-only comparison and an ablation on the same fixtures.
  The current PitchAPI evidence inventory has 12 fixture lineups marked pre-match and
  2,611 marked post-match. No observed injury, suspension or availability payload was found.
- Keep the existing rolling readiness gates and deduplication. The review adds the requirement
  to preregister the next shadow decision and degradation margin before a new candidate evaluation.
  A point-in-time replay must reject a design if post-cutoff settlements alter pre-cutoff inputs.
  The current replay does not establish readiness for a new shadow cohort or model promotion.

On the frozen 32-case local Qwen run, exact selection moved from 20 to 21. The research method,
control and evidence jointly matched 10 of 18 cases, up from 9. Tool selection remained 11 of 14
and factual grounding remained 9 of 12. Tokens per verified result fell from 591.3 to 577.4,
while total tokens rose from 10,644 to 10,970. There were two newly correct cases and one
regression. The corpus is a regression check. It provides no estimate of prospective match
accuracy or of production response latency.

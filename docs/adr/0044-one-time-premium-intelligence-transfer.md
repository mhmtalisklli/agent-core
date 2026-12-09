# ADR 0044 — One-time premium intelligence transfer

Approved for preparation under OWNER DIRECTIVE 019. Real dispatch requires a separately authorized
plan. Day-to-day model routing, Telegram, schedules, fallback and football reporting remain
FREE_ONLY. The persistent project objective is verified improvement from reusable evidence and
methods.

## Authority and scope

The one-time program contains architecture and methodology review, statistical failure research and
independent critique. Their ceilings are USD 3, USD 2 and USD 1. USD 4 is outside every work order.
The ordinary USD 1 daily guard remains. Each approved work order is restricted to the signed model
revision, endpoint, package, scope and a single paid dispatch. Reserved and settled spending count
atomically against work-order, scope, UTC-day and experiment ceilings. Restart retains reservations,
results, emergency stop and the one-time grant. Research output remains pending independent review.

The funded credential lives in a private premium profile. The free profile has a distinct key.
Credential rotation cannot change the key between free-tier verification and dispatch. A dedicated
OpenRouter key must have a verified no-reset limit at most USD 6. This provider-side guard covers
the protected reserve independently of the local ledger. The owner confirms no BYOK credentials and
no automatic top-up in the approved workspace. Usage is checked before dispatch. The system uses no
management credential. A time-limited local grant binds an authenticated owner confirmation, the
exact plan and the key. Automated retries, pricing upgrades, routing fallback, tools, payments
and additional credit purchases are outside the program.

OpenRouter's published ZDR registry supplies the exact endpoint and rates. The request pins one
endpoint, prohibits fallback and training use, and requests strict structured output with a
combined reasoning and completion cap. Current OpenAI and Google endpoints may retain content for
safety checks. The packages contain approved derived engineering summaries and synthetic examples.
They exclude private chats, credentials, restricted source data, full repository dumps and the
frozen held-out cases. The second review receives a bounded projection of the earlier validated
outputs, identified as proposals. If one earlier call settles with a known cost and an unusable
answer, the independent reviewer may challenge the available proposal and receives an explicit
missing-review status. A still-pending call, uncertain cost, or absence of any validated proposal
prevents the independent dispatch. The failed work order stays terminal.

A conservative estimate accounts for pricing tiers, caching rates, framing and output tokens.
Actual usage comes from the provider receipt. Missing usage retains the full reservation and
prevents further paid dispatch until reconciliation. Unexpected spend, route mismatch, BYOK usage
or a token-cap violation triggers the emergency stop where applicable. Provider-side acceptance
and delayed reporting remain external risks. An emergency stop cannot recall an accepted request.

## Conflicts and verification

| Previous behavior | Source | Replacement | Evidence |
| --- | --- | --- | --- |
| Sandbox-only premium ledger and no real adapter | ADR 0043 and `providers/premium_budget.py` | Real OpenRouter adapter outside production routing, with a bounded one-time grant | Mock HTTP tests verify no dispatch before approval and accounting after dispatch |
| A single OpenRouter profile and independent credential reads | `local/cli.py` and `providers/cloud.py` | Distinct protected profiles and a credential pinned for each verification-to-dispatch sequence | Profile isolation tests and read-only provider key metadata |
| Ordinary budget settings for all future paid research | `providers/premium_budget.py` | Keep default limits, add independently authorized ceilings for these three scopes | Isolated PostgreSQL validates atomic ceilings and restart recovery |
| Repeated or loosely scoped research prompts | `domains/football/daily/research_queue.py` and `providers/efficiency.py` | Signed compact work orders, single flight, saved outcomes and task-specific circuit checks | Mock HTTP tests measure zero duplicate dispatch and stop an open circuit |
| Architectural instructions are treated as permanent | ADRs and `AGENTS.md` | Replace superseded decisions through measured changes and an independent review | Preparation inventories current conflicts and locks a held-out baseline |
| A promising hypothesis is treated as progress | `domains/football/research/factor_discovery.py` | Require traceable experiment, evidence status and independent measurement before transfer or promotion | Follow-up teacher–student study compares the same frozen tasks. This study follows the paid review |

[Endpoint catalog](https://openrouter.ai/docs/api/api-reference/endpoints/list-endpoints-zdr).
[Provider routing and price caps](https://openrouter.ai/docs/guides/routing/provider-selection).
[Reasoning and completion budgets](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens).

## Local operation

`python -m agentcore.local.cli premium plan` refreshes metadata and writes the private plan.
`premium check-key` performs a read-only eligibility check. `premium status` reads local accounting.
After acceptance of the exact plan, a local owner uses `premium approve <plan-id>` and confirms the
operator key and plan phrase. On macOS, `premium approve --macos-owner <plan-id>` accepts device
owner authentication from the active console account in place of manual operator-key entry. It
still requires an interactive terminal, successful macOS authentication and the exact plan phrase.
The grant records the authentication method. The three work orders run separately in the order
architecture, statistics, independent. Local `premium run` and `premium reconcile` use the database
owner connection to settle existing reservations. The worker role retains append-only permissions
on platform events. `premium reconcile` only looks up outstanding receipts. The dashboard can stop
the route using the existing operator-authorized action.

Review findings are proposals until converted into versioned playbooks, instructions or
deterministic checks through independently measured work. The transfer does not promote a model
or alter existing football forecasts.

## Adopted methods and evidence

The validated architecture review proposed distinct keys for evidence changes, same-fixture
comparisons and progress measured by completed investigations. Its proposals were checked against
the live implementation, a frozen synthetic set and an independent deterministic archive replay.
The statistical and independent provider calls settled without validated answers. They supply no
methodology claims. Forecast accuracy on new matches remains unmeasured for the transfer.

| Previous behavior | Replacement and active source | Verification |
| --- | --- | --- |
| A similar public prompt could reuse a completed job from a different evidence revision | `daily/research_queue.py` includes the local experiment, archive and feedback references in the work identity. Equivalent public model selections can still be rebound to separate local evidence. | Regression checks distinguish a corrected experiment from the original and preserve append-only job recovery. |
| Background agents selected two free-form roles in the same answer and a syntactically valid response could complete an investigation | `daily/reasoning.py` uses `paired-diagnosis-v1` to choose one registered test. Method-specific comparison controls are selected deterministically and only verified measured pairs count as completed work. | Frozen local evaluation reports selected methods, structured validity, tokens and latency. A screened or missing comparison cannot settle a research task as complete. |
| A pooled count model was the only statistical admission comparison | `research/error_study.py` uses `validation-selected-count-reference-v1`. Each fold selects a simple comparator on the earlier validation block and records a paired proper score on the untouched block in addition to the pooled comparison. | Replays for shots, cards and corners preserve archived fixture cohorts. Changing test outcomes cannot change the validation comparator. A single fold does not support admission. |
| Validated output and successful paid methodology were hard to distinguish | `providers/premium_budget.py` and the existing usage dashboard report settled costs, unusable output, the measured comparison and the reviewed implementation decisions. | PostgreSQL records keep the review, implementation provenance and evaluation evidence independently. |

The archived numerical comparison remains retrospective. Prospective promotion still requires
previously recorded eligible forecasts on common fixtures, an independent audit and owner
approval. Proposals for a general memory service and specialist consolidation require evidence of
recurrence or avoidable handoff cost.

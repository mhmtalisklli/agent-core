# ADR 0048 — Free-first research review

Ordinary agent routing still enforces zero provider cost. The local operator may select
`FREE_FIRST` to enable a separate conditional research entry point. Switching the policy
does not grant spending authority or reopen a previous transfer plan.

The local `premium review` command accepts a reviewed evidence packet with public or
synthetic provenance. It reuses an equivalent completed review or tries the ordinary free
router with its authorization, quota, context and privacy rules. It validates evidence
references and requires an actionable research test before treating a free answer as useful.
Routine commands, scheduled workflows and private Telegram history remain outside this path.

If the free review is insufficient, the command verifies the requested model and endpoint,
current prices, token ceilings, dedicated key limits and initial accounting state. The owner
authenticates locally and confirms the exact work order and quotation. Prices and the provider
account are rechecked before the ledger makes its atomic reservation and claims the request.
Existing daily and total constraints include other premium work. The verified provider limit
still applies. The emergency switch and policy require a fresh check at both reservation and
dispatch. A reservation with unresolved cost remains held. An attempted work order is never
resent automatically. Paid receipts and validated results are stored together.
`premium review-reconcile` looks up missing cost receipts without dispatching another request.

Use `premium policy FREE_FIRST` to set the local preference and `premium status` to inspect it.
Use `premium policy FREE_ONLY` to disable the conditional entry point. A reviewed packet for
`premium review PACKET --model MODEL --endpoint ENDPOINT --max-usd CEILING` contains an
`evidence_kind` of `public` or `synthetic`, a specific `reason`, and a `packet` with the existing
research evidence, scope, objective and expected deliverable. The supplied data classification
is an operator attestation. Prepare the packet from permitted material before invoking the
command.

- [OpenRouter provider selection and maximum pricing](https://openrouter.ai/docs/guides/routing/provider-selection)
- [OpenRouter zero data retention](https://openrouter.ai/docs/guides/features/zdr)

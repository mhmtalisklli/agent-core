# Platform specialist agents

The managed scheduler opt-in loads separately versioned specialist definitions
and their generic workflows alongside existing examples.

| Specialist | Permission | Timeout | Typed completion |
| --- | --- | ---: | --- |
| system_monitor | platform:health | 10 s | Health evidence and recommendations |
| model_research | platform:catalog | 30 s | Catalog observation and availability evidence |
| model_evaluation | platform:evaluate | 60 s | Bounded model quality and resource report |

The monitor uses ready flags, PostgreSQL queries, loopback Ollama metadata,
managed backlog counts, filesystem capacity and this process's peak memory. An
unsupported memory-pressure probe stays unknown. It never remediates services.
Telegram `/systemhealth` reads its latest verified report. `/modelresearch` and
`/evaluate` queue their approved templates; `/evaluationresults` reads the latest
owned evaluation. Use `/report <run-id>` for a verified attachment.

## Model research

With explicit `AGENTCORE_SCHEDULER_PUBLIC_CATALOG=true`, research reads
OpenRouter public candidate metadata. If configured, Gemini and Groq credentials
are used solely for official model-list access. The report distinguishes
public metadata, authenticated catalog access and inference eligibility.
Ollama revisions are verified against the installed manifest. DeepSeek, Bedrock
and Hugging Face remain tracked as eligibility-unverified sources. No candidate
is activated and no weights are downloaded. The full observation is stored in
the workflow output. Event records retain normalized prices and fingerprints.
A digest is configured on the daily research template.

Gemini project billing is administered through AI Studio and Cloud Billing.
The existing Gemini API key cannot attest independent Cloud Billing state.
Groq documents spending limits for paid accounts and authenticated model-list
access does not prove the organization's plan. Both remain fail-closed.
See [Gemini billing](https://ai.google.dev/gemini-api/docs/billing)
and [Groq spend limits](https://console.groq.com/docs/spend-limits).

## Automated evaluation

The routine evaluator rotates a small subset of the existing synthetic Turkish
development set by ISO week. Results identify the dataset byte hash and slice.
The frozen held-out data is reserved for independently reviewed promotion tests.
Token reservations, request count, single attempts, provider limits and a shared
in-process model slot bound work. Telegram commands run independently of model
execution. Raw measured outputs and production authorization tests are tracked
separately. There is no automatic promotion.

For isolated cloud evaluation, set `AGENTCORE_SCHEDULER_CLOUD_CATALOG` to
`config/models/platform-cloud.toml` and provision a local evaluation template
with `input = { cloud = true, cases = 3, token_budget = 15000 }`. Its candidate
is isolated to a synthetic evaluation route. The scheduler additionally limits
daily external model-call reservations, with 12 by default. The provider still
checks the live free key, zero catalog prices, supported structured output and
its own quotas. Record missing usage as unknown.

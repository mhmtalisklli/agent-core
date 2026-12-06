# Model catalog and FREE_ONLY policy

Edit `config/models/default.toml` or point `AGENTCORE_MODEL_CATALOG` to a trusted local
catalog. Each entry declares the trusted provider, model, revision, structured capability,
allowed agents, context and completion limits, timeout and zero prices. Each agent can
declare a default and one alternate. Run the local model status command before deployment.

Strategies are LOCAL_ONLY, LOCAL_FIRST, FREE_CLOUD_FIRST, PERFORMANCE_BASED, and EXPLICIT_MODEL.
The performance strategy uses an explicitly reviewed quality score in the catalog. It does
not promote models from live observations. Explicit selection is an internal typed option.
No channel can update strategy, keys, URLs, prices or model selection through a prompt.

FREE_ONLY holds API daily and monthly caps at USD 0. Daily/monthly token caps use persisted,
transactional reservations and settled counts. Unknown counts retain their reservation for
budget protection while reports show unknown. One inference slot and at most two calls per
intent cap resource use. Cloud requests respect provider retry limits and circuit cooldowns.

External data sharing defaults to deny. The only explicit allowance is `synthetic_only`
for trusted callers authenticated outside chat, such as the evaluation script. Telegram
messages and conversation history are always private. OpenRouter requires a `:free` model,
authenticated free-tier evidence, a verified zero-price catalog entry with the structured
capability, and a zero price cap with paid fallbacks disabled. Gemini and Groq adapters
remain fail-closed because the inference keys alone do not verify the account billing tier.
A local zero-dollar limit is not a provider-side billing guarantee.

Configure credentials locally using `python -m agentcore.local.cli model key gemini`
(or `groq`, `openrouter`). Entry is hidden and files are owner-only beneath ignored
`.agentcore/model-keys/`. Never paste a key into a chat or pass it as a shell argument.

## Candidate discovery and free account verification

Run these commands in the repository from an interactive local terminal. The commands
never take a credential as an argument.

```sh
.venv/bin/python -m agentcore.local.cli model key openrouter
.venv/bin/python -m agentcore.local.cli model key groq
.venv/bin/python -m agentcore.local.cli model key gemini
.venv/bin/python -m agentcore.local.cli model check-key groq
.venv/bin/python -m agentcore.local.cli model check-key gemini
.venv/bin/python -m agentcore.local.cli model discover
.venv/bin/python -m agentcore.local.cli model discover --free
.venv/bin/python -m agentcore.local.cli model verify-openrouter 'liquid/lfm-3-1.7b:free'
```

Gemini and Groq accepted authenticated model-list reads. These endpoints cannot prove
the service account billing tier, and inference stays disabled.

Discovery performs a public GET and emits disabled observations. Unknown hosted
weights, account eligibility and licenses stay unknown in raw observations.
Runtime entries are distinct per provider and model. Managed routes never import
discovery output. The sample OpenRouter evaluation catalog is separate from runtime.
The free account plan lists 20 free requests/minute and 50/day. Do not increase limits
by buying credits. Check current account and model eligibility before inference.

| Manufacturer and revision | Verified provider evidence | Outcome |
| --- | --- | --- |
| Amazon Ergo 1.0, Amazon Ergo Open-Weights License | Bedrock `us.amazon.ergo-1.0` or `global.amazon.ergo-1.0`; USD 1 input and 3 output per million; OpenRouter `amazon/ergo-1.0` listed at the same rates | Disabled, no free endpoint verified |
| DeepSeek V4 Pro 0813, MIT | Official `deepseek-v4-pro` and OpenRouter `deepseek/deepseek-v4-pro` | Paid; disabled |
| DeepSeek V4 Flash 0731, MIT | OpenRouter `deepseek/deepseek-v4-flash-0731` listed at USD 0.06 input and 0.18 output per million. Official original Flash retired. | The specific `:free` suffix was absent from the live catalog; disabled |
| DeepSeek V4.1 Flash 1017, MIT | Official `deepseek-flash` and OpenRouter `deepseek/deepseek-v4.1-flash-1017` | Paid; disabled |

OpenRouter metadata lists these paid endpoints with up to about 1M context and
reasoning, structured and tool support. This is advertised capability, not an
AgentCore conformance result. Bedrock and DeepSeek have gated wire adapters. Groq's
public model documentation did not establish availability of any requested exact
variant. Hugging Face shows hosted DeepSeek candidates but free credit eligibility
and zero-price routing remain unverified. No weights were downloaded.

Gemini's free tier may use payloads for product improvement. Groq documents its
data handling and service exceptions. OpenRouter routing and upstream retention
vary by provider. The Bedrock Ergo card documents zero data retention and zero
operator access; Bedrock inference is nevertheless financially blocked. Use only
synthetic payloads in the sample cloud catalog.

References: [AWS Ergo card](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.html),
[DeepSeek pricing and model revisions](https://api-docs.deepseek.com/quick_start/pricing/),
[OpenRouter models API](https://openrouter.ai/api/v1/models),
[OpenRouter rate limits](https://openrouter.ai/pricing),
[Gemini pricing and data use](https://ai.google.dev/gemini-api/docs/pricing),
[Groq data handling](https://console.groq.com/docs/your-data),
[Groq model catalog](https://console.groq.com/docs/models),
[Hugging Face pricing](https://huggingface.co/docs/inference-providers/en/pricing).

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

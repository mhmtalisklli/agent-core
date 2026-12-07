# TASK-009 model availability

The Model Research workflow queries the public OpenRouter catalog and the
official Amazon-FMR and DeepSeek-AI Hugging Face metadata feeds. It also checks
authenticated Gemini and Groq catalogs using the existing keys. Catalog
observations, blocked eligibility, new free candidates, pricing changes and
expiry-related changes feed durable reports and notifications. Hub metadata
is evidence of weights only. No model weights were pulled.

| Provider/model | Eligibility and evidence |
| --- | --- |
| Ollama `qwen3:4b-instruct` | Installed digest verified. Private Master remains local. |
| Gemini `gemini-3.5-flash-lite` | Authenticated, documented Standard Free pricing and 30-day OWNER_VERIFIED record. Live text, structured output, synthetic arithmetic/plan and tool call succeeded. |
| Gemini `gemini-3.8-flash` | Reviewed Free price and same owner method. Inference attempts timed out or were unavailable. This model is omitted from the operational evaluation catalog. |
| Groq `openai/gpt-oss-20b` | Authenticated and documented Free limits. OWNER_VERIFIED. Live text, structured output, synthetic arithmetic/plan and tool call succeeded. |
| OpenRouter `nvidia/nemotron-3.5-super-vl:free` | Account and zero-price catalog gate verified. Live structured replies; one malformed/truncated output. |
| OpenRouter `liquid/lfm-3-1.7b:free` | Account and price gate verified. The current run hit a rate limit and the remaining requests stopped at the route gate. |
| Amazon Ergo | Bedrock published paid inference on `us.amazon.ergo-1.0` and `global.amazon.ergo-1.0`. OpenRouter `amazon/ergo-1.0` paid. Hub Ergo BF16, MXFP8 and DSpark metadata confirmed. No eligible free hosted endpoint. |
| DeepSeek V4 Pro, Flash, V4.1 Flash | Paid direct and OpenRouter listings, including `deepseek/deepseek-v4-pro-0813`, `deepseek/deepseek-v4-flash-0731` and `deepseek/deepseek-v4.1-flash-1017`. The exact Flash 0731 free slug was absent from the live catalog. Hub revisions and DSpark metadata are open-weight evidence only. |
| Hugging Face / Groq targeted variants | No exact Amazon Ergo or DeepSeek V4 free inference route verified. Hugging Face free credits are not treated as a zero-price route guarantee. |
| Hardware candidates | Ollama lists `deepseek-r1:1.5b` (1.1 GB) and `deepseek-r1:7b` (4.7 GB). These are candidates for a separate measured test and neither was downloaded. |

The selected Gemini and Groq models are available for explicitly requested,
synthetic-only evaluation under `config/models/owner-cloud.toml`. The current
private Master route does not include either. Exact owner checks expire 30 days
from confirmation. Use `model revoke-free <provider>` to revoke local access.
A remembered plan does not detect a later provider-side billing change on an
unchanged key. The daily system cap complements provider quotas and the
application never enables billing or buys credits.

- [Comparable development results](../../evaluations/task009-owner-models.json)
- [Gemini Flash-Lite follow-up](../../evaluations/task009-gemini-lite.json)
- [Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing)
- [Groq Free limits](https://console.groq.com/docs/rate-limits)
- [Groq structured outputs](https://console.groq.com/docs/structured-outputs)
- [Amazon Ergo](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.html)
- [DeepSeek price and identifiers](https://api-docs.deepseek.com/quick_start/pricing/)
- [OpenRouter model inventory](https://openrouter.ai/api/v1/models)
- [Ollama DeepSeek R1 variants](https://ollama.com/library/deepseek-r1)

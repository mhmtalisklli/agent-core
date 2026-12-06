# Provider extension

Register reviewed provider implementations in the trusted registry and supply catalog
entries. The provider receives a typed request containing chat messages, schema, revision,
token limits, prompt version, correlation and data classification. Return validated JSON
and usage metadata, or raise a classified exception without bodies, secrets or URLs.
Keep provider-specific endpoint and billing verification in the adapter.

Ollama uses loopback and verifies its installed digest. Gemini uses the official
`x-goog-api-key` header and generateContent schema contract. Groq and OpenRouter use
Bearer authentication and OpenAI-compatible chat completions. Quota headers are used
when available. This interface can accommodate future OpenAI and Anthropic clients under
a separately authorized policy. Hugging Face Inference Providers offers small free
monthly credits; defer until a provider-side fail-closed budget can be enforced.

- [Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing)
- [Groq free and developer tier](https://console.groq.com/docs/billing-faqs)
- [Groq rate limits](https://console.groq.com/docs/rate-limits)
- [OpenRouter free models](https://openrouter.ai/collections/free-models/)
- [OpenRouter current key metadata](https://openrouter.ai/docs/api/api-reference/api-keys/get-current-key)
- [Hugging Face pricing](https://huggingface.co/docs/inference-providers/en/pricing)

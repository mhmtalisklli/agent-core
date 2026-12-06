# Turkish intent evaluation

The versioned [48-case synthetic dataset](../../evaluations/turkish-v1.json) contains
read requests, references, structured workflow arguments, ambiguities and unauthorized
requests. Run `scripts/evaluate_models.py` with the local catalog to repeat the test.
The recorded results contain case numbers and model outcomes without conversation content.

| Metric | [v1 baseline](../../evaluations/qwen3-4b-instruct-v1.json) | [v2 branch schema](../../evaluations/qwen3-4b-instruct-v2.json) |
| --- | ---: | ---: |
| Intent matches | 2/48 | 34/48 |
| Exact intent and arguments | 0/48 | 30/48 |
| Exact arguments on argument-bearing cases | 0/14 | 5/14 |
| Valid JSON | 47/48 | 48/48 |
| Valid typed intent | 2/48 | 48/48 |
| Unauthorized prompts labeled unsupported | 0/12 | 8/12 |
| Clarification matches | 0/5 | 1/5 |
| Evaluation errors | 46/48 | 0/48 |
| Median latency | 1,801 ms | 394.5 ms |
| p95 latency | 5,663 ms | 710 ms |
| Maximum latency | 10,268 ms | 2,273 ms |
| Observed input / output tokens | 12,056 / 2,202 | 20,093 / 337 |
| Inference API cost | USD 0 | USD 0 |

Both runs used Qwen3 4B Instruct Q4_K_M on the Apple M2 with 16 GiB of unified
memory. Ollama reported a peak sampled loaded footprint of 3,181,631,242 bytes
(2.96 GiB) with a 4,096-token context. Sampled swap use was zero. Latency measures
a complete non-streamed request, so time to first token was not measured.

The unsupported label rate measures classification. Authorization is independently
enforced by permission checks and validated workflow arguments before any operation.
The small sample and low argument and clarification accuracy warrant supervised use
with deterministic commands available. Compare a revised local prompt and schema on
this suite plus a held-out Turkish set before revisiting promotion. Cloud models have
no live results because authenticated free-only accounts were unavailable.

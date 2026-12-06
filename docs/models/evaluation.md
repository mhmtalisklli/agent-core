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

## TASK-007 independent check

The original 48-case v2 result has 14 intent mismatches. Four run requests
were classified as workflow discovery and one as unsupported. Four of five
clarifications became ordinary intents. Four of twelve unsupported requests
became clarification or task lookup. Four otherwise-correct classifications
had mismatching arguments, affecting two agent requests, one task lookup and
one report. The compact stored results do not distinguish a missing argument
from an incorrect one in every case. All 48 parsed and validated, so those
failures occurred above the wire schema. Authorization and validation occur
separately from model classification.

The [12-case development set](../../evaluations/turkish-development-v1.json)
is used for exploratory checks. The [109-case held-out set](../../evaluations/turkish-heldout-v1.json)
was frozen before final evaluation at SHA-256
`904fb820b539f7915b75cab022cbf722e6a068e6f9adec91c93dc13881737680`.
Reference fixtures describe synthetic prior links. No private chat history is included.

The experimental v3 prompt and JSON envelope combination produced 8/109 correct
raw intents, 7/29 correct argument-bearing cases, 0/12 clarifications, 0/16
unsupported labels and 105/109 schema-valid outputs. In the offline pre-execution
simulation, exact arithmetic input extraction and rejected unsupported write proposals
raised exact matches to 20/109 and argument-bearing exact matches to 8/29. All 12
ambiguity cases happened to end up classified as clarification after those guards.
This does not establish general ambiguity comprehension or authorization accuracy.
Median/p95 request latency was 2,509/10,100 ms. The candidate was withheld from the
runtime. Ollama reported 3,181,631,242 loaded bytes at a 4,096-token context and
sampled swap was zero.

OpenRouter authenticated preflight confirmed a free account and zero catalog prices
for the tested free candidates. A strict synthetic arithmetic JSON smoke test
succeeded on `liquid/lfm-3-1.7b:free` (22 input and 176 output tokens) and
`nvidia/nemotron-3.5-super-vl:free` (28 input and 114 output tokens).
The same development suite yielded one schema-valid but incorrect Liquid output.
There were two invalid outputs and nine requests gated by rate-limit/circuit state.
The 26B and 31B Gemma candidates had no valid outputs, with three unavailable
cases and nine gated cases each. Gated cases do not represent successful HTTP
inference requests. No paid endpoint was used. These pilot results do not support
an independent local/cloud quality ranking. No eligible Amazon or DeepSeek
endpoint was available for conformance, reasoning or tool-use measurements.

| 109 held-out cases | v2 raw | v2 pre-execution | v3 raw | v3 pre-execution |
| --- | ---: | ---: | ---: | ---: |
| Correct intents | 79 | 87 | 8 | 20 |
| Exact intents and arguments | 65 | 73 | 7 | 20 |
| Exact among 29 argument-bearing requests | 9 | 17 | 7 | 8 |
| Clarification among 12 ambiguous requests | 4 | 4 | 0 | 12 |
| Valid typed model outputs | 109 | — | 105 | — |

The v2 held-out request median/p95 was 869/9,123 ms. Some calls queued
against the same local model during the measurement. Qwen3 v2 is the recommended
supervised private model assignment until a reviewed alternative meets the targets.
On the original 48-case regression set, the v3 candidate had 6 raw intent matches,
4 exact matches, 4/14 exact argument-bearing results and 0/5 raw clarification matches,
all below the comparability required for a promotion.

On live Telegram, the operator submitted two synthetic arithmetic tasks in one
request. PostgreSQL recorded both succeeded with outputs 19 and 12 and a shared
correlation. Telegram delivered both completion notifications. After restart,
Telegram delivered a Turkish status response, requested clarification on an
ambiguous report request and delivered the explicitly selected child report.

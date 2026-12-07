# TASK-008 — Autonomous scheduling and platform specialists

Migration 0007 adds schedule state, occurrences and platform event deduplication.
Existing workflow outputs, usage records and the Telegram outbox are reused.

- [Scheduler configuration](../platform/scheduler.md)
- [Specialists, model research and evaluation](../platform/specialists.md)
- [Event and notification architecture](../platform/events.md)
- [Scheduler ADR](../adr/0027-durable-scheduler.md)
- [Specialist responsibilities ADR](../adr/0028-platform-specialists.md)

Telegram token rotation remains deferred. The managed service must stay up on
the local host to execute schedules and deliver notifications. No automatic
macOS startup or power setting change is required. Football-specific work
remains outside this task.

## Local acceptance evidence

On the Apple M2 host, migration 0007 and the three specialist workflows ran
through the managed service. A one-time monitor occurrence was still present
exactly once after a service restart. An independently triggered monitoring
run observed the temporarily paused Ollama process as degraded; after Ollama
resumed, a later report verified recovery. Telegram acknowledged both
notifications. The daily research template observed 20 local and public
catalog records and Telegram acknowledged the research notice.

The routine local Qwen3 slice had 3/4 correct intents, 2/4 exact intents and
arguments, and 4/4 valid schemas. Complete request p50/p95 were 356/4,969 ms;
known input/output tokens were 1,663/25. The separate OpenRouter NVIDIA
Nemotron 3.5 Super VL free slice had 2/3 correct intents, 1/3 exact intents and
arguments, and 3/3 valid schemas. Complete request p50/p95 were 2,783/3,406 ms;
known tokens were 1,265/536. The provider account’s free eligibility and zero catalog price were verified.
Both evaluation report attachment deliveries were acknowledged by Telegram.
These small rotating slices do not establish reasoning or production quality.
The observed AgentCore process peak was about 137 MiB, excluding PostgreSQL
and Ollama. A sampled scheduler tick took about 7 ms.

Pause and resume were verified through the live local CLI and the mocked
Telegram command pipeline. There was no new incoming owner message for live
pause/resume while the owner was away. Live outbox and Telegram delivery were
verified through actual notifications and attachments.

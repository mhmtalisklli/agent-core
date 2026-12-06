# TASK-002 — AgentCore foundation

The foundation implements typed agent definitions and activation, deterministic
and approval workflows, PostgreSQL repositories, durable checkpoints, a single
worker, the local operator API, structured logs, and provider usage contracts.
Read the [architecture overview](../architecture/overview.md) and [ADRs](../adr/)
for the supported state and recovery model.

Local verification includes locked installation, application and checkpoint migrations,
deterministic execution, process restart and approval, repeated and concurrent
decisions, error classification, retries, timeouts, denied tools, authorization,
redaction, and interrupted worker reconciliation. CI repeats static checks, unit tests,
PostgreSQL integration tests, and secret scans on GitHub Actions.

The initial database roles are scoped to dedicated databases and may own their schemas
for local migration. The worker model assumes a single host and cooperative agent
timeouts. Retention, multi-operator identity, external tools and providers, provider
selection by workflow, and domain-specific agents are future work. Runtime state and
execution data are local to the database. This task adds no paid dependencies.

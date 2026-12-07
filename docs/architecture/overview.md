# Architecture

```mermaid
flowchart LR
    Operator --> API[FastAPI]
    subgraph AgentCore[AgentCore modular monolith]
        API --> Services[Run and approval services]
        Worker[Single database-locked worker] --> Services
        Worker --> Graph[Dynamic LangGraph]
        Graph --> Executor[Typed node executor]
        Executor --> Registries[Trusted agent and schema registries]
        Executor --> Services
        Services --> Repository[PostgreSQL repository]
        Graph --> Saver[PostgreSQL checkpointer]
    end
    TOML[Agent and workflow TOML] --> Registries
    TOML --> Services
    Examples[Arithmetic and document examples] --> Registries
    Repository --> DB[(PostgreSQL)]
    Saver --> DB
```

One process hosts the API and has at most one active worker for a database. A PostgreSQL
advisory lock controls acquisition. A run-level claim token fences application writes after
reconciliation. A disconnected worker attempts bounded recovery, and a worker waiting on
another owner's advisory lock stays unready until it can acquire it.

The worker compiles the persisted workflow snapshot. Each node maps the run input or previous
output to its registered input schema and validates output before writing a completed attempt.
A committed result is reusable under the exact run and node identity; the graph checkpoints
its progress separately. On recovery an interrupted attempt consumes its budget; a prior
retryable failure retains its retry deadline. An approval is recorded transactionally before
the run becomes eligible to resume.

Cancellation records an operator event and reaches a terminal state at a safe boundary.
Timeouts are cooperative; a synchronous CPU-bound agent can exceed its budget. Claim fencing
applies to application records. External effects and independently saved graph checkpoints
do not participate in that transaction, so external operations need their own idempotency
and stronger isolation before use.

The local operator token protects execution payloads and administrative routes. Logs use
predefined fields and codes. Migration credentials own the application and checkpoint schema
objects, and the runtime uses explicitly granted data access. The runtime can record mock
provider usage; tracing is disabled and no external model is required.

The approved future owner communication boundary is documented in
[ADR 0015](../adr/0015-master-agent-communication.md). The diagrams and operational commands
above describe the implemented local engine.

TASK-004 implements the [Master Agent and persistent communication layer](../communication/architecture.md)
with a mock transport. Operator scope, conversation and delivery records remain distinct from
domain workflows. ADRs [0016](../adr/0016-durable-communication.md),
[0017](../adr/0017-operator-identity.md) and [0018](../adr/0018-typed-master-intents.md)
describe persistence, authorization and the future intent interpreter boundary.

TASK-005 adds Telegram as a transport adapter through the existing Master Agent and
[local service management](../operations/local-service.md). No inbound HTTP listener is needed
for Telegram long polling.

TASK-006 adds a bounded model interpretation worker, a FREE_ONLY provider router and
PostgreSQL model-call records. The Master Agent continues to execute through the existing
typed capability and ownership boundary. See the [model architecture](../models/catalog.md)
and [intent ADR](../adr/0022-typed-model-intent.md).

Task delegation links independently verified registered workflow runs to one owner request. The
Master Agent validates workflow allowlists and submits typed plans atomically. Provider discovery
produces reviewable observations independently of runtime routing and control. See
[controlled delegation](../adr/0025-controlled-delegation.md) and
[model data classification](../adr/0024-model-data-classification.md).

The managed service runs PostgreSQL-backed scheduling alongside the existing communication and
workflow workers. [Platform events](../platform/events.md) are projected by the Master Agent
through the durable outbox.

The [football domain](../football/architecture.md) connects through versioned agent and workflow registrations.

Football research uses [append-only evidence and independent audits](../football/research/predictions.md).

The [football data research extension](../tasks/TASK-010.1.md) persists source-scoped facts and coverage separately from the statistical prediction pipeline.

# Architecture

```mermaid
flowchart LR
    Operator --> API[FastAPI]
    subgraph AgentCore[AgentCore modular monolith]
        API --> Services[Run and approval services]
        Worker[Single database-locked worker] --> Services
        Worker --> Graph[LangGraph workflows]
        Graph --> Executor[Agent executor]
        Executor --> Registry[Versioned agent registry]
        Executor --> Services
        Services --> Repository[PostgreSQL repository]
        Provider[Mock provider] -. optional integration .-> Services
        Graph --> Saver[PostgreSQL checkpointer]
    end
    Config[Agent TOML and environment] --> Registry
    Repository --> DB[(PostgreSQL)]
    Saver --> DB
```

One process hosts the API and one worker thread. The worker uses a PostgreSQL advisory lock
and claims queued runs transactionally. It reconciles abandoned running attempts and runs
on startup. A completed agent attempt stores its result before the graph advances so recovery
can reuse the result. The graph uses durable synchronous checkpoints. Decision recording and
run re-queuing share a transaction. An identical repeat returns the existing decision.

The initial stages validate input, compute a permission-checked integer sum, and verify the
result. These stages are deterministic and safe to replay after interruption. Future
side-effecting tools need their own durable idempotency guarantees. The timeout is cooperative
and applies to each attempt. A hung synchronous CPU operation requires process isolation
before it can be supported.

Runtime tables contain input and results. The local bearer token restricts all versioned API
routes to one operator. The service emits predefined log fields and codes with no payloads or
exception texts. PostgreSQL timestamps use UTC and the API can render a configured timezone.

The mock provider supplies a structured response and usage metadata. Usage can be stored with
the run. The deterministic workflows make no provider calls. Future providers, operators,
scheduling, retention, and domain code are outside the foundation.

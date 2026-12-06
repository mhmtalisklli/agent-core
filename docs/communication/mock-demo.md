# Local mock communication demo

Finish the regular local database initialization in the [README](../../README.md). Apply
migration 0003 and the checkpoint setup with the owner credentials. Reapply the runtime grants.
Stop any other AgentCore execution worker for this database before running the walkthrough.

```sh
set -a
. .agentcore/postgres.env
. .agentcore/runtime.env
set +a
uv run --locked python scripts/mock_communication_demo.py
```

The demo reads the owner DSN from `.agentcore/postgres.env` only for explicit provisioning of a
synthetic operator, account and private binding. It runs commands, queries and delivery with
the restricted runtime DSN. Supply a different local provisioning file with `--owner-env`.
The commands and responses in this walkthrough are synthetic.

The walkthrough sends `/start`, `/status`, `/agents` and `/workflows`, then runs and inspects
the arithmetic workflow and receives its completion notification. It submits a second workflow,
receives opaque interactive actions, approves it through the mock transport and verifies the
stored outputs. It preserves one pending `/cost` response across application shutdown and
recreation, replays the original external update and injects an unauthorized update.
The final assertions verify that exactly two runs exist and neither replay nor unauthorized
input produces an extra reply. It retains the demo conversation and execution records locally.

The mock provider is an in-memory stand-in for a transport and stays alive across the demo's
application restart. PostgreSQL is the source of truth for accepted inbox items, output intents,
cursor, correlation and ownership. Use an actual external adapter only in the later transport task.

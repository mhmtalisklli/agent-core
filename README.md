# AgentCore

AgentCore is a modular, extensible, locally hosted multi-agent orchestration platform.
The foundation demonstrates deterministic agents and a durable approval gate using PostgreSQL
and LangGraph. Both demos run without a model or paid API.

## Local setup

Install PostgreSQL 17 binaries on your path, uv, and optionally Gitleaks for pre-push checks.
Use the repository root for the commands below.

```sh
uv python install 3.13.18
uv sync --locked --python 3.13.18
uv run --locked python scripts/local_postgres.py start
set -a
. .agentcore/postgres.env
set +a
uv run --locked alembic upgrade head
uv run --locked python -m agentcore.cli setup-checkpoints
uv run --locked python scripts/local_postgres.py grant-runtime
set -a
. .agentcore/runtime.env
set +a
uv run --locked uvicorn agentcore.api.app:create_app --factory --host 127.0.0.1 --port 8000 --no-access-log
```

The PostgreSQL script owns a separate data directory under `.agentcore/` and uses loopback
port 55432. It creates `agentcore` and `agentcore_test` with separate restricted login roles
and generated credentials. The owner DSN in `postgres.env` runs migrations and initializes
checkpoints. The runtime DSN in `runtime.env` has object-level DML grants and no DDL rights.
Reapply grants after migrations. Restart the API to load new TOML definitions. Use a short checkout path if the OS limits Unix socket path length.
An existing PostgreSQL installation can also be used by provisioning dedicated databases and
roles and filling the variables in [.env.example](.env.example). Apply the application migration
and the checkpoint setup with the corresponding schema privileges. Emit timestamps in UTC by
default or set `AGENTCORE_PRESENTATION_TIMEZONE` to an IANA timezone for API responses.

Stop the API with Ctrl-C and stop only this checkout's database with
`uv run --locked python scripts/local_postgres.py stop`.

## Demos

In another terminal, load the generated environment and run:

```sh
set -a
. .agentcore/postgres.env
set +a
uv run --locked python scripts/demo.py deterministic
uv run --locked python scripts/demo.py document
uv run --locked python scripts/demo.py approval
# Restart the API at this point to demonstrate durable resume.
uv run --locked python scripts/demo.py approval --decide RUN_ID APPROVAL_ID
```

The sample sums `[1, 2, 4]` and returns total 7 and count 3. The approval run pauses before
processing. The document demo returns a nested analysis and tag list, with two distinct nodes
using the same registered normalization agent. A repeated identical decision returns the existing decision. A different decision
for an already decided request returns HTTP 409. Submitting the same idempotency key with
different input also returns 409.

## API

OpenAPI is available at `http://127.0.0.1:8000/docs`. The health and readiness endpoints
are public on the local listener. Send the operator token as a Bearer credential for all
`/api/v1` endpoints, including reads containing execution details.

## Checks

```sh
uv sync --locked --python 3.13.18
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy
uv run --locked pytest tests/unit
uv run --locked pytest tests/integration -q -rs
uv run --locked pytest --cov=agentcore --cov-report=term-missing
gitleaks git --staged --redact
gitleaks git --log-opts=--all --redact
```

Load the dedicated `AGENTCORE_TEST_DATABASE_URL` before running PostgreSQL tests. The tests
verify the database and role names before applying migrations. They retain their generated rows
inside the dedicated test database and skip when no test URL is provided.

For the optional local runtime-role regression check, first run the integration suite to
initialize the test schema, then run
`uv run --locked python scripts/local_postgres.py grant-runtime --test` and source
`.agentcore/test-runtime.env` with exported variables. CI provisions the restricted test
login and runs this check automatically.

See the [architecture overview](docs/architecture/overview.md),
[ADRs](docs/adr/), and [TASK-002 scope](docs/tasks/TASK-002.md).

## Configure agents and workflows

The application composition root registers trusted models and trusted versioned callables in
[the example catalog](src/agentcore/examples/catalog.py). Application developers can supply
their own catalog and registries without editing the executor or graph builder. A TOML
file selects entries from those registries. Model and implementation identifiers must be
versioned according to the application's release policy.

```toml
[[agents]]
id = "summarize_input"
version = "1.0.0"
implementation = "document_normalize"
implementation_version = "1.0.0"
input_schema = "document.input@1"
output_schema = "document.input@1"
active = true
permissions = []
policy = { max_attempts = 2, timeout_seconds = 5, retry_delay_seconds = 0.1 }
```

```toml
[[workflows]]
id = "clean_text"
version = "1.0.0"
entrypoint = "clean"

[[workflows.nodes]]
id = "clean"
agent = "summarize_input"
agent_version = "1.0.0"
source = "run"
terminal = true
```

The default source is `previous`, the last agent output on the current path. A mapping
such as `{ values = "run.values", result = "previous" }` assembles a new input object.
Only object keys can be traversed. A node uses a single `next` edge, a terminal marker,
or one trusted versioned `router` with a `routes` table. An approval node uses
`kind = "approval"` and a `next` edge. Rejection ends the run. One approval per run and
one path at a time are supported. See [default workflows](config/workflows/default.toml).

An optional `workflow_version` selects an active version at submission. Otherwise the newest
active numeric version is selected. An existing idempotency key with the same request returns
its original run before current configuration is consulted. Started runs retain their
graph and agent snapshots. Keep referenced trusted code and schemas available to resume them.

## Operator controls and retention

Use `POST /api/v1/workflows/runs/{run_id}/cancel` to cancel a queued or waiting run or to
request cancellation of running work. Running work remains running until its next safe
boundary. Use `GET /api/v1/workflows/runs/{run_id}/events` to inspect state changes and
`GET /api/v1/retention/preview` to inspect up to 100 terminal runs older than
`AGENTCORE_RETENTION_DAYS` (default 30). Preview performs no writes. Active runs and pending
approvals are protected. Agent and workflow locations are configured via
`AGENTCORE_AGENT_CONFIG` and `AGENTCORE_WORKFLOW_CONFIG`.

For an upgrade from revision 0001, finish or cancel active work before migration and back
up the dedicated database. Completed runs and their attempts remain readable. In-flight
legacy runs lack the pinned graph snapshot and fail with `workflow_version_unavailable`
when claimed. Revision 0002 has no lossless downgrade.

## Master Agent and mock communication

The Master Agent is the logical owner interface. Use the
[synthetic walkthrough](docs/communication/mock-demo.md) to exercise Turkish deterministic
commands, verified workflow notifications, interactive approval, duplicate rejection and
restart recovery. See the [command reference](docs/communication/commands.md) and
[communication architecture](docs/communication/architecture.md). Telegram and natural-language
model integration are separate future tasks.

## Telegram and the local service

Use the [Telegram setup guide](docs/operations/telegram-setup.md) to configure a private bot
and pair an operator. The [local management CLI](docs/operations/local-service.md) initializes
and manages only AgentCore's dedicated services. On macOS, the
[LaunchAgent template](docs/operations/launchd.md) supports optional login-time startup.

The [local control center](docs/operations/control-center.md) shows the running platform,
football research and provider usage at `http://127.0.0.1:8000/` after the frontend is built.

## Natural-language Master Agent

Configure the [local Ollama runtime](docs/models/local.md) and see the
[Turkish command guide](docs/models/natural-language.md). Model routing is FREE_ONLY
and private chat stays local. The [model catalog](docs/models/catalog.md) explains
explicit synthetic-only evaluation with eligible cloud providers.

TASK-007 adds owner-scoped batch delegation, disabled-by-default model discovery and a frozen Turkish
evaluation set. See [TASK-007](docs/tasks/TASK-007.md) for commands and provider onboarding.

TASK-008 adds [durable scheduling and platform specialists](docs/tasks/TASK-008.md).

TASK-009 adds the [auditable football domain](docs/tasks/TASK-009.md).

TASK-010 adds [statistical football research and immutable predictions](docs/tasks/TASK-010.md).

See [TASK-010.1](docs/tasks/TASK-010.1.md) for source permissions, coverage and local data operations.

[Daily football research and evaluation](docs/tasks/TASK-011.md)

[Operational readiness and advanced football models](docs/tasks/TASK-011.1.md)

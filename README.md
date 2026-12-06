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
uv run --locked uvicorn agentcore.api.app:create_app --factory --host 127.0.0.1 --port 8000 --no-access-log
```

The PostgreSQL script owns a separate data directory under `.agentcore/` and uses loopback
port 55432. It creates `agentcore` and `agentcore_test` with separate restricted login roles
and generated credentials. Use a short checkout path if the OS limits Unix socket path length.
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
uv run --locked python scripts/demo.py approval
# Restart the API at this point to demonstrate durable resume.
uv run --locked python scripts/demo.py approval --decide RUN_ID APPROVAL_ID
```

The sample sums `[1, 2, 4]` and returns total 7 and count 3. The approval run pauses before
processing. A repeated identical decision returns the existing decision. A different decision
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

See the [architecture overview](docs/architecture/overview.md),
[ADRs](docs/adr/), and [TASK-002 scope](docs/tasks/TASK-002.md).

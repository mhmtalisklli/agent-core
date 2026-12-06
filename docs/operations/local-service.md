# Local service management

Run from the checkout root:

| Command suffix for `uv run --locked python -m agentcore.local.cli` | Operation |
|---|---|
| `setup` | Start the dedicated PostgreSQL cluster, apply application migrations, initialize checkpoints and grant runtime permissions. |
| `start` | Start PostgreSQL if needed and launch one checkout-owned service. |
| `stop` | Request cooperative shutdown through the private Unix socket, then stop the dedicated PostgreSQL cluster. |
| `restart` | Stop and start the managed service. |
| `status` | Show process, worker and communication readiness, schema revision, queue counts and last polling/delivery timestamps where available. |
| `doctor` | Include a fresh Telegram identity and webhook check if enabled. |
| `logs` | Read the last lines of the protected local service log. |
| `telegram setup`, `telegram verify`, `telegram pair` | Configure and verify the local bot, then provision a private binding separately. |

The checkout-private control directory and file lock identify the application. Management
commands use its owner-only Unix socket rather than matching process names or sending signals
to unverified PIDs. PostgreSQL commands target only the marked checkout-owned cluster on port
55432. The runtime role serves normal workflows and communication. Provisioning and migration
use the separate owner role. Use a checkout path short enough for the Unix socket path limit.

The managed app starts the execution worker and optional communication loop with no incoming
network listener. The existing diagnostics FastAPI application remains a separate local
interface. Avoid starting a second execution worker against the same database while testing.
The run and communication advisory locks provide an additional PostgreSQL ownership boundary.

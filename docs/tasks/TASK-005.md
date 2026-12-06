# TASK-005 — Telegram integration and local service management

The Telegram adapter uses direct asynchronous HTTPS and the persistent inbox, cursor,
outbox and Master Agent. Local pairing uses a single-use challenge and terminal confirmation.
The local manager controls the dedicated PostgreSQL cluster and one private service socket.
Managed report attachments are generated from successful, owned runs and validated with
size, media type, file ownership boundary and digest checks.

Automated tests use mocked HTTPS and real PostgreSQL for persistence. A live test requires
local bot token setup and the owner's private-chat pairing. Telegram and natural-language LLM
integration are separate stages. No live conversation or credential belongs in CI.

- [Telegram setup](../operations/telegram-setup.md)
- [Secure pairing](../operations/telegram-pairing.md)
- [Service management](../operations/local-service.md)
- [Optional macOS LaunchAgent](../operations/launchd.md)
- [Troubleshooting](../operations/telegram-troubleshooting.md)

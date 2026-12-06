# Telegram setup

AgentCore uses Telegram Bot API over outbound HTTPS. A local webhook, public IP, port
forwarding, paid broadcasts and a Telegram framework are unnecessary. The host needs to
remain awake and connected. The integration is disabled in a clean checkout.

From the repository root, install PostgreSQL 17 command-line tools and uv, then run:

```sh
uv sync --locked
uv run --locked python -m agentcore.local.cli setup
uv run --locked python -m agentcore.local.cli telegram setup
uv run --locked python -m agentcore.local.cli telegram verify
uv run --locked python -m agentcore.local.cli telegram pair
uv run --locked python -m agentcore.local.cli start
uv run --locked python -m agentcore.local.cli doctor
```

Create the bot in BotFather using your own Telegram account. If you previously pasted the token
into a chat, terminal command, or shared document, revoke it in BotFather and use its replacement.
The setup command prompts without echo, validates `getMe`, checks `getWebhookInfo`,
and stores the token in the ignored owner-only `.agentcore/telegram.token` file (mode 0600).
It records the verified bot's account identifier in `.agentcore/telegram.env`.
Start associates that account with the numeric bot identity in PostgreSQL.
Setup leaves an existing webhook in place and reports the conflict.

The `AGENTCORE_TELEGRAM_*` settings cover enablement, account ID, token-file reference,
poll/read/connect timeouts, batch size, retry ceiling and attempts, rate limits, update types,
message size and Turkish language. The token reference must point to a private regular file
owned by the local user. Files can live in a user-chosen protected directory. Do not put the
token in the process arguments, command history, Git or public CI configuration.

For a synthetic run, send `/run deterministic {"values":[1,2,4]}`, then send
`/task <run-id>` and `/report <run-id>` after success. The report is generated from
the verified result. Send `/run approval {"values":[1,2,4]}` to verify interactive approval.
See [secure pairing](telegram-pairing.md), [service controls](local-service.md),
and [troubleshooting](telegram-troubleshooting.md).
[Official Telegram Bot API](https://core.telegram.org/bots/api)

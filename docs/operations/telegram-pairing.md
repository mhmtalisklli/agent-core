# Secure local operator pairing

1. Stop a running AgentCore service before pairing, and use `setup` to prepare the dedicated database.
2. Run `uv run --locked python -m agentcore.local.cli telegram pair` in your local terminal.
3. In Telegram, send the displayed single-use challenge to the verified bot in a private chat.
4. Verify the exact user and chat IDs displayed in the terminal and type `yes` locally.
5. Start the service and send `/start` from the paired chat.

A pairing challenge is random, lasts three minutes and is consumed by the confirmation
step. The local command holds the poller lock. Ordinary service operation has no pairing
handler and does not authorize the first sender. Telegram user/chat IDs are extracted from
the provider envelope, not entered as assertions in a chat command. Pairing proof text is
excluded from message storage. A different identifier or a group cannot claim this private binding.

The default allowed workflows are `deterministic,approval`. Set an explicit comma-separated
list with `telegram pair --workflows deterministic,approval,document` if appropriate.
Normal Telegram commands cannot change these grants. To revoke a binding, use the local
migration role on the dedicated database to deactivate the associated canonical operator in
`communication_operators`. Re-check all installations using the same bot before restarting.
To rotate a token for the same bot, stop the service, rerun Telegram setup with the replacement
token, then restart. The same verified numeric bot identity retains the existing binding and cursor.

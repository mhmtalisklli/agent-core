# Telegram troubleshooting

| Reported state | Local recovery |
|---|---|
| `invalid_token` | Rotate or correct the token with BotFather, rerun local Telegram setup and restart. |
| `webhook_conflict` | Inspect the integration that owns the webhook and decide which transport should remain. AgentCore leaves it intact and does not drop its pending updates. |
| `poll_conflict` | Find and stop the other poller for the same bot, then restart AgentCore. The current receiver pauses instead of fighting the other poller. |
| `forbidden` or failed deliveries | Check that the bot was started in the paired private chat and is not blocked. Resolve access before requesting another report or notification. |
| Network interruption | Check outbound HTTPS access and use `doctor`. Polling uses bounded exponential delay with jitter and respects the provider's rate-limit delay. |
| PostgreSQL interruption | Recover the dedicated cluster using `setup` if needed. The worker re-acquires ownership and reopens the durable inbox and outbox. |
| `delivery_unknown` | Verify the private conversation. An ambiguous send is never automatically replayed. If needed, explicitly request the result again with `/task` or `/report`. |

Telegram can expire pending updates after 24 hours. AgentCore cannot recover expired
provider updates. After prolonged inactivity it omits the stale offset and starts a fresh
deduplication epoch when the first new update commits. Restart never requests an explicit
drop of pending updates. The platform stores authorized conversation content locally
under database access controls. Application-level message encryption, retention policy
and user-managed deletion remain technical debt.

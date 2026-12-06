# ADR 0020 — Local Telegram pairing

Bind each communication account to the numeric Telegram bot identity verified by `getMe`.
Refuse an active webhook. Verify an unpredictable challenge from a private sender/chat
pair, then require explicit confirmation in the local terminal. Keep the challenge alive
only in memory for a short period and consume it once. Use existing canonical operators,
workflow allowlists and capabilities after provisioning.

Store the bot token in an owner-only protected file referenced by typed settings, separate
from runtime metadata. Exclude it from Git and suppress HTTP URL and wire logging. Treat
the local admin terminal as the provisioning authority. Telegram messages cannot manage access.

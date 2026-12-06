# ADR 0018 — Deterministic Master Agent intents

Commands parse into typed arguments and pass through one capability and ownership boundary.
The Master Agent obtains statuses, results, decisions and usage from existing services.
It answers in Turkish and keeps deterministic commands independent of model availability.
A future trusted interpreter can propose the same typed commands. Model output must pass
the same authorization path, and no free-form planning or recursive delegation is enabled.

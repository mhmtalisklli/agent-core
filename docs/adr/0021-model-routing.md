# ADR 0021 — Free-only model routing

Route through a trusted catalog with per-agent assignments, one process inference slot,
persistent token reservations and at most two calls. External sharing defaults to deny.
Only a trusted synthetic-only policy and provider-side free eligibility can allow cloud
inference. Report unknown quota and usage explicitly. Keep paid budgets at zero.

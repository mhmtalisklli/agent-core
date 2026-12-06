# ADR 0001 — Modular monolith

Use one process with API, services, persistence, orchestration, providers, security, and
observability modules. The API calls services and services own database transactions.
The supervised worker thread shares the package and depends on service interfaces.
This keeps local operation small and leaves project logic outside the core.

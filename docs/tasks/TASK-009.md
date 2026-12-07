# TASK-009 — Football foundation and domain agents

- [Architecture and schema](../football/architecture.md)
- [Provider and license inventory](../football/sources.md)
- [Competition catalog, data dictionary, ingestion and Telegram](../football/operations.md)
- [Model availability and owner verification](../models/task009-models.md)
- [Domain ADR](../adr/0029-football-observation-boundary.md)
- [Verification ADR](../adr/0030-owner-free-tier-attestation.md)

## Live evidence

All ten requested competitions yielded persisted records. The eight domestic
2026/27 imports yielded 2,670 fixtures and 411 observed results. The reviewed
2025/26 input produced 2,941 fixtures, including Champions League and Europa
League qualifiers. Repeating this complete import reported 2,941 unchanged,
zero inserted and zero changed. The separate 2024/25 Europa League archive
added 189 results. Current-season UEFA data was unavailable from the approved
source. 2025/26 Turkish scores were incomplete (99/306). The current data audit
found 548 past date listings with no result, 2,670 fixtures without a reliable
UTC kickoff and 411 finished matches without advanced statistics.

A durable one-time scheduled ingestion, descriptive team report and data
audit completed. Telegram acknowledged the authorized digest document. Local
startup and PostgreSQL logs are kept out of the repository. During live
development, frozen Pydantic report attributes initially caused a validation
failure after the import transaction committed. Immutable copies now produce
reports and the additional typed tool regression covers that path.

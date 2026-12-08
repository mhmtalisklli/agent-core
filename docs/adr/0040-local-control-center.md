# ADR 0040 — Local control center

Accepted under the scope of TASK-017.

The managed AgentCore process serves the compiled React application and the
existing FastAPI workflow API on one IPv4 loopback listener. The listener reuses
the running workflow and scheduler services and their PostgreSQL database.
Football read projections are supplied through
the domain's dashboard extension.

The control center exposes sanitized read projections only on the local origin.
The listener checks the peer address, Host, and Origin. Dashboard API calls
require the local client header. Changes additionally require the existing
operator bearer credential, confirmation and the bound owner's capability.
Cancellation and schedule control call their original service operations.
Retry is supported for failed tasks with a provisioned scheduler occurrence.

Reads use a dedicated, two-connection PostgreSQL pool with read-only
transactions, timeouts, pagination, and immutable artifact caching. Higher
cost coverage queries share a short-lived server-side sample. Browser polling
pauses when a page is hidden and retains the selected filters. Static acceptance
artifacts are useful to verify application projections. PostgreSQL remains
authoritative for the runtime.

The dashboard displays saved forecast cutoffs and links an official settlement
to its original forecast identity. Archive and independent comparative scores
retain their recorded provenance. Factor usage, learned coefficients,
neutralization effects and nonlinear split counts have separate displays.

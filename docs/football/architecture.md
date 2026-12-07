# Football domain architecture

The managed AgentCore service composes the football extension from
`src/agentcore/domains/football`. Domain contracts, providers, PostgreSQL
repositories, deterministic services, and typed tool bindings remain separate
from the generic executor and graph builder. Reviewed TOML loads versioned
agent, workflow, competition and schedule definitions. The Master Agent owns
authorization, read commands, job submission and artifact delivery.

Migration 0008 introduces the isolated `football` schema. The runtime role may
read and append match observations and update request counters. Only the schema
owner may change table definitions. A fixture revision includes a stable league,
season and home/away identity, with cup stage where required. Team identifiers
are normalized names scoped to observations. Cross-provider club aliases
require explicit review. Conflicting provider changes cannot overwrite the
known record. A source round can change without changing a domestic fixture ID.

Enable the extension with protected local `AGENTCORE_FOOTBALL_ENABLED=true`.
The primary catalog is `config/football/catalog.toml`. Eight domestic
competitions have current-season mappings. UEFA competitions have a historical
source and surface explicit current-season gaps.

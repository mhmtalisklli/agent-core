# ADR 0010 — Configuration-driven graphs

Compile bounded, reachable, acyclic sequential graphs from TOML. Each node specifies a
next node, terminal marker, or named trusted router. Agent nodes pin a version. The
input comes from the original payload, previous output, or named field mappings.
The approval node may occur once in a graph and rejects by ending the run.

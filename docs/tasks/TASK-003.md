# TASK-003 — Dynamic agent engine and execution resilience

## Initial review

The executor validates arithmetic types by agent ID. Completion and approval routing hardcode
the demo nodes, and checkpoint state assumes integer-valued output. Attempts and result reuse
key on the agent ID, which collides when the same agent appears twice. Recovery reclassifies
errors with a fixed string list and drops any unexpired retry delay. Timeouts are cooperative.
Agent definitions are stored on the run, but graph definitions and trusted code references
are missing. A disconnected worker exits and lock contention leaves it permanently unready.
Approval decisions are durable but there is no cancellation or operator transition history.
The development role owns both the application schema and checkpoint tables.

## Implementation

- Versioned schema and implementation registries and TOML workflow snapshots.
- Generic LangGraph state, mapping, terminal edges, and one durable approval per run.
- Node-scoped results, persistent retry deadlines, worker reacquisition and claim fencing.
- Cancellation, run transition events, retention preview, and separate local runtime credentials.
- Arithmetic regression and a document workflow with the same agent assigned to two nodes.

Revision 0002 preserves legacy history, changes the attempt primary key, and adds run snapshots
and run events. Existing incomplete revision 0001 runs lack graph snapshots and must be
completed before upgrade or re-submitted afterward. No history is automatically removed.

## Architecture addendum

The Master Agent is the future sole owner-facing communication interface. TASK-003 adds no
transport or conversational runtime. The [ADR](../adr/0015-master-agent-communication.md)
and [backlog](ARCH-ADDENDUM-001.md) describe Telegram long polling and the provider-independent
design. Current typed run, correlation, audit, approval and usage contracts remain available
to the future service.

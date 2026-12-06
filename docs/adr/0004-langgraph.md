# ADR 0004 — LangGraph orchestration

Use LangGraph graphs with the PostgreSQL checkpointer and synchronous durability.
Use the workflow run UUID as the checkpoint thread ID. Agent input and definitions
are pinned on the run. Keep graph versions stable for in-flight runs.

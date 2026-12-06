# TASK-007 — Model quality and controlled delegation

The runtime keeps Ollama as the private Master Agent route and preserves the v2
prompt while evaluating an experimental v3 separately. Migration 0006 persists typed
child plans for explicit, authorized batch requests. The model cannot define workflow
code, select an owner or expand the list of allowed workflows.

- [Controlled delegation](../adr/0025-controlled-delegation.md)
- [Classification](../adr/0024-model-data-classification.md)
- [Evaluation methodology](../adr/0026-model-evaluation.md)
- [Provider onboarding and catalog](../models/catalog.md)
- [Evaluation results](../models/evaluation.md)

Example using only synthetic arithmetic:

```text
/batch [{"workflow_id":"deterministic","input":{"values":[12,7]}},{"workflow_id":"deterministic","input":{"values":[5,-2,9]}}]
```

Use `/batchstatus <request UUID>` to inspect the verified child states and
`/report <child run UUID>` for a particular report. Ordinary workflows retain
their existing authorization and approval behavior. Arithmetic and document analysis
demonstrate registered, typed, time-bounded read-only tools. Tool outcomes are
logged with correlation metadata and persisted through the existing agent attempt audit.

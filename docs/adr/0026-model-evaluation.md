# ADR 0026 — Independent model evaluation

Accepted for TASK-007. Retain the 48-case regression set and distinguish development
(12 cases) from the frozen held-out set (109 cases). Record dataset and prompt hashes
with the provider/model and separate raw model output from the pre-execution
pipeline. Database and communication integration tests cover actual authorization
and execution. Report any shared-quota, availability, context and schema constraints
with results. Benchmark observations never change runtime routes automatically.

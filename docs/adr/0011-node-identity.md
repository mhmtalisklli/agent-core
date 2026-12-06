# ADR 0011 — Node execution identity

Store attempts under run, node, and attempt number. Keep agent identity as metadata.
Enforce a unique successful record per node and reuse committed output across recovery.
A new claim token fences stale workers from changing an application run or attempt.

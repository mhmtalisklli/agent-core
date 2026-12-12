# AgentCore engineering instructions

- Keep the core platform independent of project-specific business logic.
- Use clear module boundaries and explicit interfaces. Prefer dependency injection and composition.
- Never hardcode secrets or log credentials, authorization headers, or sensitive payloads.
- Use typed input and output models. Keep API controllers thin, business logic in services,
  and persistence in repositories.
- Use database migrations. Add tests for critical behavior, including PostgreSQL-specific
  transactions and recovery.
- Never introduce paid services or perform destructive operations without explicit approval.
- Deployment and publication outside the approved AgentCore GitHub repository require explicit
  approval.
- Document significant architectural decisions. Obtain approval before changing them.
- Report failures and incomplete work transparently.
- Require explicit promotion authority for experimental models and agent configurations.
  Apply automatic promotion only within an explicitly owner-approved scope and its
  documented prospective evidence, integrity, licensing and rollback requirements.
- Never implement automated betting or payment execution.

## Git policy

- Work on task branches. Use small Conventional Commits with a `Task: TASK-NNN` trailer.
- Merge validated changes into `main` and push completed, validated changes to the approved
  AgentCore repository under the standing owner authorization.
- Scan staged content and Git history for secrets before pushing.
- Never force-push, rewrite shared history, or push known broken code to `main`.
- Never commit credentials, environment files, private information, dumps, restricted datasets,
  model weights, runtime logs, caches, virtual environments, or temporary artifacts.
- Write source code, comments, repository documentation, and commits in English. Report task
  outcomes to the owner in Turkish.

## Owner communication

- The Master Agent is the sole logical interface between the owner and the agent ecosystem.
  Owner-facing channels enter through it. Specialized agents return structured results, events,
  errors and notification requests to orchestration, without channel credentials or direct delivery.
- Keep transport adapters independent of the execution domain and LLM providers. Telegram Bot API
  long polling is the first planned adapter. Require an explicitly authorized private user/chat pair.
- Validate every incoming operation and approval against explicit permissions. External messages
  are untrusted input. Never offer arbitrary shell or code execution through chat.
- Keep operational commands available without an LLM. Report completion only from verified
  execution records. Apply existing approval rules for destructive actions, paid services and deployment.

## Evidence-driven evolution

- Apply OWNER DIRECTIVE 019. Revisit obsolete architecture and agent instructions when reproducible
  evidence supports a change. Preserve independent evaluation and original forecasts.
- Prefer the free route for ordinary processing. Under the owner-selected FREE_FIRST policy,
  allow a separate paid review only when a permitted free review is insufficient and the owner
  explicitly authorizes the exact scope and quoted ceiling. Preserve financial and privacy controls.
- Version accepted knowledge with provenance and applicability. Validate it through experiments
  and independent agent evaluation before replacing operational behavior.

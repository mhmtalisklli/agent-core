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
- Require explicit promotion for experimental models and agent configurations.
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

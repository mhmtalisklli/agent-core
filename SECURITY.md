# Security policy

Report suspected vulnerabilities privately through GitHub private vulnerability reporting
when available. If it is unavailable, ask the repository owner for a private contact channel
without including vulnerability details, credentials, or exploit material in a public issue.

The supported development line is `main`. Run the API on loopback and set a high-entropy token.
The token grants the local operator access to execution payloads and decisions. Protect the
database and its backups as sensitive data, including LangGraph checkpoints. Rotate credentials
following accidental exposure. Keep the application and test roles separate.

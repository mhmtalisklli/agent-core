# ADR 0002 — Python and uv

Use CPython 3.13 and uv with the checked-in universal lockfile. Validate on macOS
ARM64 and Linux CI. Pin Python 3.13.18 in developer and CI commands and use a local
virtual environment. Dependency updates require resolution and verification.

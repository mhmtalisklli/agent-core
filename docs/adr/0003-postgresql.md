# ADR 0003 — PostgreSQL persistence

Use PostgreSQL 17, Psycopg 3, SQLAlchemy and Alembic. Repository statements own
database access and service methods own commits. The application and checkpointer
manage their own schema revisions. The checkout-owned development cluster uses
dedicated application and test databases and login roles.

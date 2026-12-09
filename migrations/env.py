from alembic import context
from sqlalchemy import create_engine, pool

from agentcore.communication import models as communication_models
from agentcore.domains.football import repositories as football_repositories
from agentcore.domains.football.research.store import ResearchRow
from agentcore.domains.football.statpal_store import StatPalObservationRow
from agentcore.settings import Settings

settings = Settings()
metadata = football_repositories.Base.metadata
assert metadata is communication_models.Base.metadata
assert ResearchRow.metadata is metadata
assert StatPalObservationRow.metadata is metadata


def include_name(name, type_, parent_names):
    if type_ == "schema":
        return name in {None, "football"}
    if type_ == "table":
        return parent_names["schema_qualified_table_name"] in metadata.tables
    return True


if context.is_offline_mode():
    context.configure(url=settings.sqlalchemy_url, target_metadata=metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()
else:
    engine = create_engine(settings.sqlalchemy_url, poolclass=pool.NullPool, hide_parameters=True)
    with engine.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=metadata,
            include_name=include_name,
            include_schemas=True,
        )
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()

from alembic import context
from sqlalchemy import create_engine, pool

from agentcore.persistence.models import Base
from agentcore.settings import Settings

settings = Settings()


def include_name(name, type_, parent_names):
    if type_ == "table":
        return parent_names["schema_qualified_table_name"] in Base.metadata.tables
    return True


if context.is_offline_mode():
    context.configure(
        url=settings.sqlalchemy_url, target_metadata=Base.metadata, literal_binds=True
    )
    with context.begin_transaction():
        context.run_migrations()
else:
    engine = create_engine(settings.sqlalchemy_url, poolclass=pool.NullPool, hide_parameters=True)
    with engine.connect() as connection:
        context.configure(
            connection=connection, target_metadata=Base.metadata, include_name=include_name
        )
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()

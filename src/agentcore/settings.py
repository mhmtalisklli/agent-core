from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AGENTCORE_", env_file=".env", extra="ignore", hide_input_in_errors=True
    )

    database_url: SecretStr
    operator_token: SecretStr
    checkpoint_database_url: SecretStr | None = None
    agent_config: Path = Path("config/agents/default.toml")
    workflow_config: Path = Path("config/workflows/default.toml")
    retention_days: int = Field(default=30, ge=1, le=3650)
    presentation_timezone: str = "UTC"
    poll_seconds: float = Field(default=0.2, gt=0, le=10)

    @field_validator("database_url", "checkpoint_database_url")
    @classmethod
    def validate_database(cls, value: SecretStr | None) -> SecretStr | None:
        if value is not None and not value.get_secret_value().startswith("postgresql://"):
            raise ValueError("Use a postgresql:// database URL")
        return value

    @field_validator("operator_token")
    @classmethod
    def validate_token(cls, value: SecretStr) -> SecretStr:
        token = value.get_secret_value()
        if len(token) < 32 or not token.isascii() or any(c.isspace() for c in token):
            raise ValueError("Operator token needs at least 32 non-whitespace ASCII characters")
        return value

    @field_validator("presentation_timezone")
    @classmethod
    def validate_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except ZoneInfoNotFoundError:
            raise ValueError("Use a valid IANA timezone") from None
        return value

    @property
    def sqlalchemy_url(self) -> str:
        return self.database_url.get_secret_value().replace(
            "postgresql://", "postgresql+psycopg://", 1
        )

    @property
    def checkpoint_dsn(self) -> str:
        return (self.checkpoint_database_url or self.database_url).get_secret_value()

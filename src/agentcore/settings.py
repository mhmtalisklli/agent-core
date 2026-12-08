from pathlib import Path
from typing import Literal
from uuid import UUID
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
    football_enabled: bool = False
    football_public_analysis: bool = False
    football_catalog: Path = Path("config/football/catalog.toml")
    football_daily_requests: int = Field(default=12, ge=1, le=80)
    pitchapi_daily_requests: int = Field(default=12_000, ge=200, le=14_000)
    scheduler_enabled: bool = False
    scheduler_catalog: Path = Path("config/platform/schedules.toml")
    scheduler_poll_seconds: float = Field(default=2, ge=1, le=60)
    scheduler_cooldown_seconds: int = Field(default=900, ge=60, le=86400)
    scheduler_public_catalog: bool = False
    scheduler_cloud_catalog: Path | None = None
    scheduler_cloud_daily_requests: int | None = Field(default=None, ge=1)
    model_enabled: bool = False
    model_project_cloud: str | None = None
    model_catalog: Path = Path("config/models/default.toml")
    model_prompt: Path = Path("prompts/master/intent/v2.txt")
    model_daily_tokens: int = Field(default=100_000, ge=1)
    model_monthly_tokens: int = Field(default=1_000_000, ge=1)
    model_daily_api_usd: Literal[0] = 0
    model_monthly_api_usd: Literal[0] = 0
    telegram_enabled: bool = False
    telegram_account_id: UUID | None = None
    telegram_token_file: Path = Path(".agentcore/telegram.token")
    telegram_poll_timeout: int = Field(default=25, ge=1, le=50)
    telegram_connect_timeout: float = Field(default=5, gt=0, le=30)
    telegram_read_timeout: float = Field(default=10, gt=0, le=60)
    telegram_batch_size: int = Field(default=20, ge=1, le=20)
    telegram_retry_ceiling: float = Field(default=60, ge=1, le=300)
    telegram_max_attempts: int = Field(default=3, ge=1, le=5)
    telegram_send_interval: float = Field(default=1.1, ge=1, le=60)
    telegram_message_limit: int = Field(default=4000, ge=256, le=4096)
    telegram_allowed_updates: tuple[Literal["message", "callback_query"], ...] = Field(
        default=("message", "callback_query"),
        min_length=1,
        max_length=2,
    )
    daily_activity_summary_hour: int | None = Field(default=20, ge=0, le=23)
    dashboard_enabled: bool = True
    dashboard_port: int = Field(default=8000, ge=1024, le=65535)
    telegram_language: Literal["tr"] = "tr"
    artifact_directory: Path = Path(".agentcore/artifacts")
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

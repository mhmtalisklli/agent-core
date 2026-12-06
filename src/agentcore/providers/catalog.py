import tomllib
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from agentcore.contracts import Contract
from agentcore.providers.base import LLMProvider, MockLLMProvider
from agentcore.providers.cloud import CloudName, CloudProvider
from agentcore.providers.ollama import OllamaLLMProvider


class ModelConfig(Contract):
    id: str
    provider: Literal["ollama", "mock"] | CloudName
    manufacturer: str | None = None
    license: str | None = None
    model: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_./:-]{0,127}$")
    revision: str = Field(pattern=r"^(?:[a-f0-9]{12,64}|unversioned)$")
    enabled: bool = True
    quality_score: float | None = Field(default=None, ge=0, le=1)
    agents: frozenset[str]
    capabilities: frozenset[Literal["structured"]]
    context_limit: int = Field(ge=512, le=8192)
    output_limit: int = Field(ge=32, le=1024)
    timeout_seconds: float = Field(gt=0, le=30)

    @model_validator(mode="after")
    def local_revision(self) -> "ModelConfig":
        if self.provider == "ollama" and self.revision == "unversioned":
            raise ValueError("Ollama weights require a pinned digest")
        return self

    concurrency: Literal[1] = 1
    input_cost_usd: Literal[0] = 0
    output_cost_usd: Literal[0] = 0


class ModelCatalog(Contract):
    policy: Literal["FREE_ONLY"] = "FREE_ONLY"
    strategy: Literal[
        "LOCAL_ONLY", "FREE_CLOUD_FIRST", "LOCAL_FIRST", "PERFORMANCE_BASED", "EXPLICIT_MODEL"
    ] = "LOCAL_ONLY"
    external_policy: Literal["deny", "synthetic_only", "synthetic_and_approved_public"] = "deny"
    fallback_enabled: bool = True
    models: tuple[ModelConfig, ...]
    routes: dict[str, tuple[str, ...]]

    @model_validator(mode="after")
    def configured(self) -> "ModelCatalog":
        by_id = {model.id: model for model in self.models}
        if len(by_id) != len(self.models):
            raise ValueError("Duplicate model IDs")
        for agent, identifiers in self.routes.items():
            if not 1 <= len(identifiers) <= 2 or len(set(identifiers)) != len(identifiers):
                raise ValueError("An agent needs one default and at most one distinct alternate")
            for identifier in identifiers:
                model = by_id.get(identifier)
                if (
                    model is None
                    or agent not in model.agents
                    or "structured" not in model.capabilities
                ):
                    raise ValueError("Unregistered or unauthorized model assignment")
        return self

    @classmethod
    def load(cls, path: Path) -> "ModelCatalog":
        with path.open("rb") as stream:
            return cls.model_validate(tomllib.load(stream))

    def for_agent(self, agent: str) -> tuple[ModelConfig, ...]:
        by_id = {model.id: model for model in self.models}
        return tuple(by_id[key] for key in self.routes.get(agent, ()) if by_id[key].enabled)


class ProviderRegistry:
    def __init__(self, ollama: OllamaLLMProvider | None = None) -> None:
        self.ollama = ollama or OllamaLLMProvider()
        self.cloud = {
            name: CloudProvider(name, Path(".agentcore/model-keys") / name)
            for name in ("gemini", "groq", "openrouter", "deepseek", "bedrock", "huggingface")
        }
        self.providers: dict[str, LLMProvider] = {
            "ollama": self.ollama,
            "mock": MockLLMProvider(),
            **self.cloud,
        }

    def resolve(self, provider: str) -> LLMProvider:
        return self.providers[provider]

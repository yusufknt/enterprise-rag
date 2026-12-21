"""Settings: secrets and paths from the environment, everything else from config/*.yaml."""

from __future__ import annotations

from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class LLMProvider(StrEnum):
    GEMINI = "gemini"
    FAKE = "fake"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_provider: LLMProvider = LLMProvider.FAKE
    gemini_api_key: SecretStr | None = None  # Google AI Studio key (Gemini Developer API)
    vertex_api_key: SecretStr | None = None  # Vertex AI express-mode key
    # ...or Vertex AI with Application Default Credentials (`gcloud auth application-default login`)
    google_cloud_project: str | None = None
    google_cloud_location: str = "global"
    config_dir: Path = ROOT / "config"
    data_dir: Path = ROOT / "data"
    eval_dir: Path = ROOT / "eval"
    index_name: str = "structure"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    def index_dir(self, name: str | None = None) -> Path:
        return self.data_dir / "index" / (name or self.index_name)

    @property
    def embedding_cache(self) -> Path:
        return self.data_dir / "cache" / "embeddings.sqlite"


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class EmbeddingSpec(_Frozen):
    model: str
    query_prefix: str = ""


class RerankerSpec(_Frozen):
    model: str


class LLMRole(_Frozen):
    model: str
    thinking_level: str = "low"


class RateLimitSpec(_Frozen):
    rpm: int = Field(gt=0)
    tpm: int = Field(gt=0)


class LLMRoles(_Frozen):
    generator: LLMRole
    judge: LLMRole
    question_writer: LLMRole  # drafts and critic-checks the test set (`ragintel eval generate`)
    rate_limits: dict[str, RateLimitSpec] = Field(default_factory=dict)


class ModelsConfig(_Frozen):
    embedding: EmbeddingSpec
    reranker: RerankerSpec
    llm: LLMRoles


class RetrievalDefaults(_Frozen):
    candidates: int = Field(gt=0)
    rrf_k: int = Field(gt=0)
    rerank_depth: int = Field(gt=0)
    context_k: int = Field(gt=0)
    min_rerank_score: float


class Price(_Frozen):
    input: Decimal
    output: Decimal


class Pricing(_Frozen):
    version: str
    per_tokens: int
    prices: dict[str, Price]

    def cost(self, model: str, input_tokens: int, output_tokens: int) -> Decimal:
        price = self.prices.get(model)
        if price is None:
            raise KeyError(f"no price for model {model!r} in config/pricing.yaml")
        return (price.input * input_tokens + price.output * output_tokens) / self.per_tokens


class UserSpec(_Frozen):
    user_id: str
    groups: tuple[str, ...]
    key_sha256: str


class UsersConfig(_Frozen):
    users: tuple[UserSpec, ...]


def _load(path: Path) -> Any:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_models(settings: Settings) -> ModelsConfig:
    return ModelsConfig.model_validate(_load(settings.config_dir / "models.yaml"))


def load_retrieval(settings: Settings) -> RetrievalDefaults:
    return RetrievalDefaults.model_validate(_load(settings.config_dir / "retrieval.yaml"))


def load_pricing(settings: Settings) -> Pricing:
    return Pricing.model_validate(_load(settings.config_dir / "pricing.yaml"))


def load_users(settings: Settings) -> UsersConfig:
    return UsersConfig.model_validate(_load(settings.config_dir / "users.yaml"))

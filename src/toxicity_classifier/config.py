from pathlib import Path
from typing import Annotated

from pydantic import Field, SecretStr, StringConstraints, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-fA-F]{64}$", to_lower=True)]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="TOXICITY_",
        extra="ignore",
        frozen=True,
    )

    model_version: str = Field(default="model-v1.0.0", pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")
    model_path: Path = Field(
        default_factory=lambda data: Path(
            "models", "releases", data["model_version"], "toxicity_lr.joblib"
        )
    )
    model_sha256: Sha256 = "d5ddf85b3fdde6dc94377898707e7bb519b1084cd0328d3c3180974e0459c3c4"


class DatabaseSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="TOXICITY_DB_",
        extra="ignore",
        frozen=True,
    )

    host: str = Field(min_length=1)
    port: int = Field(ge=1, le=65535)
    name: str = Field(min_length=1)
    user: str = Field(min_length=1)
    password: SecretStr = Field(min_length=1)


class AuthSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="TOXICITY_AUTH_",
        extra="ignore",
        frozen=True,
        hide_input_in_errors=True,
    )

    jwt_secret: SecretStr
    token_ttl_minutes: int = Field(default=30, ge=1, le=1440)

    @field_validator("jwt_secret")
    @classmethod
    def validate_secret(cls, value: SecretStr) -> SecretStr:
        if len(value.get_secret_value().strip()) < 32:
            raise ValueError("Секрет JWT должен содержать минимум 32 символа")
        return value

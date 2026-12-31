"""Typed application settings loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="JARVIS_",
        env_ignore_empty=True,
        extra="ignore",
    )

    llm_provider: Literal["ollama", "openai", "gemini", "anthropic"] = "ollama"
    llm_model: str = "llama3"
    llm_base_url: str = "http://localhost:11434"
    llm_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("OPENAI_API_KEY", "JARVIS_OPENAI_API_KEY")
    )
    gemini_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("GEMINI_API_KEY", "JARVIS_GEMINI_API_KEY")
    )
    anthropic_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("ANTHROPIC_API_KEY", "JARVIS_ANTHROPIC_API_KEY"),
    )
    data_dir: Path = Path("data")
    allowed_dir: Path = Path(".")
    request_timeout: float = Field(default=30.0, gt=0, le=300)
    max_retries: int = Field(default=2, ge=0, le=5)
    max_history_messages: int = Field(default=20, ge=2, le=200)
    stt_provider: Literal["local", "openai"] = "local"
    stt_model: str = "small"
    tts_provider: Literal["auto", "elevenlabs", "local"] = "auto"
    elevenlabs_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("ELEVENLABS_API_KEY", "JARVIS_ELEVENLABS_API_KEY"),
    )
    elevenlabs_voice_id: str = Field(
        default="",
        validation_alias=AliasChoices("ELEVENLABS_VOICE_ID", "JARVIS_ELEVENLABS_VOICE_ID"),
    )
    elevenlabs_model_id: str = Field(
        default="eleven_turbo_v2_5",
        validation_alias=AliasChoices("ELEVENLABS_MODEL_ID", "JARVIS_ELEVENLABS_MODEL_ID"),
    )
    elevenlabs_stability: float = Field(default=0.5, ge=0, le=1)
    elevenlabs_similarity_boost: float = Field(default=0.75, ge=0, le=1)
    openai_image_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "OPENAI_IMAGE_API_KEY", "JARVIS_OPENAI_IMAGE_API_KEY"
        ),
    )
    tavily_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("TAVILY_API_KEY", "JARVIS_TAVILY_API_KEY")
    )
    stt_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("STT_API_KEY", "JARVIS_STT_API_KEY")
    )
    image_provider: Literal["openai", "flux", "gemini"] = "openai"
    flux_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("FLUX_API_KEY", "JARVIS_FLUX_API_KEY")
    )
    image_model: str = "gpt-image-1"
    image_output_dir: Path = Path("outputs/images")
    shell_enabled: bool = False
    wake_word: str = ""
    interrupt_hotkey: str = "<ctrl>+<shift>+space"
    host: str = "127.0.0.1"
    port: int = Field(default=8765, ge=1, le=65535)

    @field_validator(
        "llm_api_key",
        "openai_api_key",
        "gemini_api_key",
        "anthropic_api_key",
        "elevenlabs_api_key",
        "openai_image_api_key",
        "tavily_api_key",
        "stt_api_key",
        "flux_api_key",
        mode="before",
    )
    @classmethod
    def empty_secrets_are_missing(cls, value: object) -> object:
        raw = value.get_secret_value() if isinstance(value, SecretStr) else value
        if isinstance(raw, str) and not raw.strip():
            return None
        return value

    def provider_api_key(self) -> str | None:
        """Return the credential for the selected provider without exposing it in reprs."""
        secret = {
            "openai": self.openai_api_key or self.llm_api_key,
            "gemini": self.gemini_api_key or self.llm_api_key,
            "anthropic": self.anthropic_api_key or self.llm_api_key,
        }.get(self.llm_provider)
        return secret.get_secret_value() if secret else None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

"""Settings loaded from environment variables (and a local, git-ignored .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


class ConfigError(RuntimeError):
    """Raised when required configuration (such as an API key) is missing."""


def _int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc


@dataclass(frozen=True)
class Settings:
    provider: str = "gemini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    context_strategy: str = "summarize"
    max_history_messages: int = 10
    max_context_tokens: int = 6000
    request_timeout_seconds: int = 30
    max_retries: int = 2

    @classmethod
    def from_env(cls) -> "Settings":
        settings = cls(
            provider=os.getenv("LLM_PROVIDER", "gemini").strip().lower(),
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
            openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip(),
            context_strategy=os.getenv("CONTEXT_STRATEGY", "summarize").strip().lower(),
            max_history_messages=_int("MAX_HISTORY_MESSAGES", 10),
            max_context_tokens=_int("MAX_CONTEXT_TOKENS", 6000),
            request_timeout_seconds=_int("REQUEST_TIMEOUT_SECONDS", 30),
            max_retries=_int("MAX_RETRIES", 2),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        if self.provider not in {"gemini", "openai"}:
            raise ConfigError("LLM_PROVIDER must be 'gemini' or 'openai'")
        if self.context_strategy not in {"summarize", "truncate"}:
            raise ConfigError("CONTEXT_STRATEGY must be 'summarize' or 'truncate'")
        if self.max_history_messages < 2:
            raise ConfigError("MAX_HISTORY_MESSAGES must be at least 2")
        if self.provider == "gemini" and not self.gemini_api_key:
            raise ConfigError(
                "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        if self.provider == "openai" and not self.openai_api_key:
            raise ConfigError(
                "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key."
            )

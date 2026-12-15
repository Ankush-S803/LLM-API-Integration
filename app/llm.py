"""Provider-agnostic LLM client with friendly, typed errors.

Every provider returns plain text and raises `LLMError` on failure, so the rest of
the app never has to know which SDK is underneath.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal, Protocol

from .config import Settings

logger = logging.getLogger(__name__)

Role = Literal["user", "assistant"]


@dataclass
class Message:
    role: Role
    content: str


class LLMError(Exception):
    """A failure talking to the LLM, carrying a message that is safe to show the user."""

    #: kind -> (HTTP status for our API, user-facing message, retryable?)
    KINDS = {
        "timeout": (504, "The AI took too long to respond. Please try again.", True),
        "network": (503, "Couldn't reach the AI service. Check your connection and try again.", True),
        "rate_limit": (429, "The AI service is receiving too many requests right now. Please wait a moment and try again.", True),
        "server": (502, "The AI service had a temporary problem. Please try again.", True),
        "auth": (500, "The server's AI API key is missing or invalid. Please contact the administrator.", False),
        "model_not_found": (500, "The AI model configured on the server doesn't exist or is no longer available. Set GEMINI_MODEL / OPENAI_MODEL in .env to a current model.", False),
        "bad_request": (400, "The AI service rejected this request. Try rephrasing your message.", False),
        "blocked": (422, "The AI declined to answer that message. Try rephrasing it.", False),
        "empty": (502, "The AI returned an empty response. Please try again.", True),
        "unknown": (500, "Something went wrong while talking to the AI. Please try again.", False),
    }

    def __init__(self, kind: str, detail: str = ""):
        if kind not in self.KINDS:
            kind = "unknown"
        self.kind = kind
        self.status_code, self.user_message, self.retryable = self.KINDS[kind]
        self.detail = detail
        super().__init__(f"{kind}: {detail}" if detail else kind)


class LLMClient(Protocol):
    def generate(self, system_prompt: str, messages: list[Message]) -> str:
        """Return the assistant's reply to `messages`, or raise LLMError."""


def _looks_like_timeout(exc: BaseException) -> bool:
    return "timeout" in type(exc).__name__.lower() or "timed out" in str(exc).lower()


def _classify_status(code: int | None) -> str:
    if code in (401, 403):
        return "auth"
    if code == 429:
        return "rate_limit"
    if code == 404:
        return "model_not_found"
    if code in (408, 504):
        return "timeout"
    if code is not None and code >= 500:
        return "server"
    if code is not None and 400 <= code < 500:
        return "bad_request"
    return "unknown"


class GeminiClient:
    """Google Gemini via the official `google-genai` SDK."""

    def __init__(self, api_key: str, model: str, timeout_seconds: int):
        from google import genai
        from google.genai import types

        self._types = types
        self.model = model
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=timeout_seconds * 1000),
        )

    def generate(self, system_prompt: str, messages: list[Message]) -> str:
        from google.genai import errors

        types = self._types
        contents = [
            types.Content(
                # Gemini calls the assistant role "model".
                role="model" if m.role == "assistant" else "user",
                parts=[types.Part(text=m.content)],
            )
            for m in messages
        ]
        try:
            response = self._client.models.generate_content(
                model=self.model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.7,
                ),
            )
        except errors.APIError as exc:
            raise LLMError(_classify_status(getattr(exc, "code", None)), str(exc)) from exc
        except Exception as exc:  # network / timeout errors come from the HTTP library
            raise LLMError("timeout" if _looks_like_timeout(exc) else "network", str(exc)) from exc

        text = None
        try:
            text = response.text
        except Exception:  # .text can raise when the candidate was blocked
            text = None
        if not text or not text.strip():
            feedback = getattr(response, "prompt_feedback", None)
            if feedback is not None and getattr(feedback, "block_reason", None):
                raise LLMError("blocked", str(feedback.block_reason))
            raise LLMError("empty", "no text in response")
        return text.strip()


class OpenAIClient:
    """OpenAI via the official `openai` SDK."""

    def __init__(self, api_key: str, model: str, timeout_seconds: int):
        from openai import OpenAI

        self.model = model
        # Retries are handled by ChatService so both providers behave the same.
        self._client = OpenAI(api_key=api_key, timeout=timeout_seconds, max_retries=0)

    def generate(self, system_prompt: str, messages: list[Message]) -> str:
        import openai

        payload = [{"role": "system", "content": system_prompt}]
        payload += [{"role": m.role, "content": m.content} for m in messages]
        try:
            response = self._client.chat.completions.create(
                model=self.model, messages=payload, temperature=0.7
            )
        except openai.APITimeoutError as exc:
            raise LLMError("timeout", str(exc)) from exc
        except openai.APIConnectionError as exc:
            raise LLMError("network", str(exc)) from exc
        except openai.APIStatusError as exc:
            raise LLMError(_classify_status(exc.status_code), str(exc)) from exc
        except openai.OpenAIError as exc:
            raise LLMError("unknown", str(exc)) from exc

        try:
            text = response.choices[0].message.content
        except (AttributeError, IndexError):
            text = None
        if not text or not text.strip():
            raise LLMError("empty", "no text in response")
        return text.strip()


def build_client(settings: Settings) -> LLMClient:
    if settings.provider == "openai":
        return OpenAIClient(settings.openai_api_key, settings.openai_model, settings.request_timeout_seconds)
    return GeminiClient(settings.gemini_api_key, settings.gemini_model, settings.request_timeout_seconds)

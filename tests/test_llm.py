"""Error mapping for the real provider clients, with the network call mocked out."""

from types import SimpleNamespace

import httpx
import openai
import pytest
from google.genai import errors as genai_errors

from app.config import ConfigError, Settings
from app.llm import GeminiClient, LLMError, Message, OpenAIClient


def gemini_raising(exc):
    client = GeminiClient("fake-key", "gemini-test", 5)

    def boom(**_):
        raise exc

    client._client = SimpleNamespace(models=SimpleNamespace(generate_content=boom))
    return client


@pytest.mark.parametrize(
    "code, kind",
    [(404, "model_not_found"), (429, "rate_limit"), (401, "auth"), (403, "auth"), (400, "bad_request"), (500, "server"), (503, "server")],
)
def test_gemini_api_errors_are_classified(code, kind):
    exc = genai_errors.APIError(code, {"error": {"message": "x", "status": "X"}})
    with pytest.raises(LLMError) as info:
        gemini_raising(exc).generate("sys", [Message("user", "hi")])
    assert info.value.kind == kind


def test_gemini_timeout_and_network():
    with pytest.raises(LLMError) as info:
        gemini_raising(httpx.ReadTimeout("timed out")).generate("sys", [Message("user", "hi")])
    assert info.value.kind == "timeout"
    with pytest.raises(LLMError) as info:
        gemini_raising(httpx.ConnectError("refused")).generate("sys", [Message("user", "hi")])
    assert info.value.kind == "network"


def test_gemini_maps_roles_and_empty_response():
    client = GeminiClient("fake-key", "gemini-test", 5)
    seen = {}

    def fake(**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(text="  ", prompt_feedback=None)

    client._client = SimpleNamespace(models=SimpleNamespace(generate_content=fake))
    with pytest.raises(LLMError) as info:
        client.generate("sys", [Message("user", "a"), Message("assistant", "b"), Message("user", "c")])
    assert info.value.kind == "empty"
    assert [c.role for c in seen["contents"]] == ["user", "model", "user"]
    assert seen["config"].system_instruction == "sys"


def test_openai_errors_are_classified():
    client = OpenAIClient("fake-key", "gpt-test", 5)
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")

    def raising(exc):
        def boom(**_):
            raise exc

        client._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=boom)))

    raising(openai.APITimeoutError(request=request))
    with pytest.raises(LLMError) as info:
        client.generate("sys", [Message("user", "hi")])
    assert info.value.kind == "timeout"

    raising(openai.RateLimitError("slow down", response=httpx.Response(429, request=request), body=None))
    with pytest.raises(LLMError) as info:
        client.generate("sys", [Message("user", "hi")])
    assert info.value.kind == "rate_limit"


def test_missing_api_key_is_a_clear_config_error():
    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        Settings(provider="gemini", gemini_api_key="").validate()

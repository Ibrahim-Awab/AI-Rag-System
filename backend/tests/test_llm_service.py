"""
OpenAIProvider: request parameters and error mapping, using the SDK's real
exception classes and a fake client (no network). One `llm` test calls the
real API when OPENAI_API_KEY is configured:  pytest -m llm
"""

from types import SimpleNamespace

import httpx2
import openai
import pytest

from app.core.config import Settings
from app.core.exceptions import (
    LLMNotConfiguredError,
    LLMProviderError,
    LLMQuotaExceededError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from app.services.llm_service import OpenAIProvider, get_llm_provider

URL = "https://api.openai.com/v1/chat/completions"
REQUEST = httpx2.Request("POST", URL)
MESSAGES = [{"role": "user", "content": "Hi"}]


def status_error(cls, status: int, body=None):
    return cls("error from provider", response=httpx2.Response(status, request=REQUEST), body=body)


class FakeCompletions:
    def __init__(self, error=None):
        self.error, self.kwargs = error, None

    def create(self, **kwargs):
        self.kwargs = kwargs
        if self.error:
            raise self.error
        return SimpleNamespace(
            model="gpt-4o-mini-2024-07-18",
            choices=[SimpleNamespace(message=SimpleNamespace(content="  Answer [Source 1].  "), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=420, completion_tokens=12),
        )


def provider_with(error=None, key="sk-test") -> tuple[OpenAIProvider, FakeCompletions]:
    provider = OpenAIProvider(Settings(_env_file=None, openai_api_key=key, embedding_preload=False))
    completions = FakeCompletions(error)
    provider._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return provider, completions


def test_successful_call_parameters_and_result():
    provider, completions = provider_with()
    result = provider.generate(MESSAGES)
    assert completions.kwargs == {
        "model": "gpt-4o-mini", "messages": MESSAGES, "temperature": 0.2, "max_completion_tokens": 800,
    }
    assert result.answer == "Answer [Source 1]."  # whitespace stripped
    assert (result.prompt_tokens, result.completion_tokens, result.finish_reason) == (420, 12, "stop")
    assert result.model == "gpt-4o-mini-2024-07-18"


def test_missing_key():
    provider, completions = provider_with(key="")
    assert not provider.is_configured()
    with pytest.raises(LLMNotConfiguredError):
        provider.generate(MESSAGES)
    assert completions.kwargs is None  # never attempted


@pytest.mark.parametrize(
    "error,expected_type,message_part",
    [
        (status_error(openai.AuthenticationError, 401), LLMProviderError, "authentication failed"),
        (status_error(openai.PermissionDeniedError, 403), LLMProviderError, "no access"),
        (status_error(openai.NotFoundError, 404), LLMProviderError, "was not found"),
        (status_error(openai.RateLimitError, 429), LLMRateLimitError, "rate limit"),
        (status_error(openai.RateLimitError, 429, {"code": "insufficient_quota"}), LLMQuotaExceededError, "credits"),
        # The exact shape OpenAI returned for an account without credits (Dec 2026):
        (status_error(openai.RateLimitError, 429, {"code": "credit_balance_exhausted", "type": "insufficient_quota"}),
         LLMQuotaExceededError, "credits"),
        (status_error(openai.BadRequestError, 400), LLMProviderError, "rejected the request"),
        (status_error(openai.InternalServerError, 500), LLMProviderError, "returned an error"),
        (openai.APITimeoutError(request=REQUEST), LLMTimeoutError, "too long"),
        (openai.APIConnectionError(request=REQUEST), LLMProviderError, "Could not reach"),
    ],
)
def test_error_mapping(error, expected_type, message_part):
    provider, _ = provider_with(error)
    with pytest.raises(expected_type) as caught:
        provider.generate(MESSAGES)
    assert message_part.lower() in caught.value.message.lower()


def test_status_codes_of_mapped_errors():
    assert (LLMRateLimitError.status_code, LLMTimeoutError.status_code, LLMProviderError.status_code) == (429, 504, 502)


def test_get_llm_provider():
    assert isinstance(get_llm_provider(Settings(_env_file=None, embedding_preload=False)), OpenAIProvider)


@pytest.mark.llm
def test_real_openai_call():
    from app.core.config import get_settings

    settings = get_settings()
    if not settings.llm_configured:
        pytest.skip("OPENAI_API_KEY not configured")
    result = get_llm_provider(settings).generate(
        [{"role": "system", "content": "Reply with exactly: OK"}, {"role": "user", "content": "Say it."}]
    )
    assert "OK" in result.answer
    assert result.prompt_tokens > 0

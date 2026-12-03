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
from app.services.llm_service import GeminiProvider, OpenAIProvider, get_llm_provider

@pytest.fixture(autouse=True)
def no_retry_sleep(monkeypatch):
    """Retries are tested for their COUNT; real backoff sleeps would only slow the suite."""
    monkeypatch.setattr(OpenAIProvider, "RETRY_DELAYS", (0.0, 0.0))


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


class SequenceCompletions(FakeCompletions):
    """Raises the given errors in order, then succeeds."""

    def __init__(self, errors):
        super().__init__()
        self.errors, self.calls = list(errors), 0

    def create(self, **kwargs):
        self.calls += 1
        if self.errors:
            self.error = self.errors.pop(0)
        else:
            self.error = None
        return super().create(**kwargs)


def provider_with_sequence(errors, monkeypatch):
    provider, _ = provider_with()
    completions = SequenceCompletions(errors)
    provider._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return provider, completions


def test_transient_errors_are_retried_then_succeed(monkeypatch):
    provider, completions = provider_with_sequence(
        [openai.APITimeoutError(request=REQUEST), status_error(openai.InternalServerError, 500)], monkeypatch
    )
    assert provider.generate(MESSAGES).answer == "Answer [Source 1]."
    assert completions.calls == 3


def test_rate_limit_retried_until_attempts_run_out(monkeypatch):
    provider, completions = provider_with_sequence([status_error(openai.RateLimitError, 429)] * 5, monkeypatch)
    with pytest.raises(LLMRateLimitError):
        provider.generate(MESSAGES)
    assert completions.calls == 3  # 1 attempt + 2 retries


@pytest.mark.parametrize(
    "error",
    [
        status_error(openai.RateLimitError, 429, {"code": "credit_balance_exhausted", "type": "insufficient_quota"}),
        status_error(openai.AuthenticationError, 401),
        status_error(openai.BadRequestError, 400),
    ],
)
def test_permanent_errors_are_not_retried(error, monkeypatch):
    provider, completions = provider_with_sequence([error] * 3, monkeypatch)
    with pytest.raises(Exception):
        provider.generate(MESSAGES)
    assert completions.calls == 1  # waiting can't fix these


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


# --- Gemini (OpenAI-compatible endpoint) ----------------------------------------

def gemini_settings(**overrides) -> Settings:
    return Settings(_env_file=None, llm_provider="gemini", gemini_api_key="g-test",
                    openai_api_key="", embedding_preload=False, **overrides)


def test_gemini_is_selected_and_configured_by_its_own_key():
    assert isinstance(get_llm_provider(gemini_settings()), GeminiProvider)
    # An OpenAI key alone doesn't configure Gemini, and the reverse.
    assert not Settings(_env_file=None, llm_provider="gemini", openai_api_key="sk-x", embedding_preload=False).llm_configured
    assert not Settings(_env_file=None, llm_provider="openai", gemini_api_key="g-x", embedding_preload=False).llm_configured
    assert gemini_settings().llm_configured
    assert gemini_settings().llm_model == "gemini-2.5-flash"


def test_gemini_request_uses_its_model_endpoint_and_no_thinking():
    provider = GeminiProvider(gemini_settings())
    completions = FakeCompletions()
    provider._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    provider.generate(MESSAGES)
    assert completions.kwargs["model"] == "gemini-2.5-flash"
    assert completions.kwargs["reasoning_effort"] == "none"
    assert "generativelanguage.googleapis.com" in provider.base_url


def test_openai_requests_have_no_gemini_only_parameters():
    provider, completions = provider_with()
    provider.generate(MESSAGES)
    assert "reasoning_effort" not in completions.kwargs
    assert provider.base_url is None


def test_gemini_auth_error_names_the_right_key():
    provider = GeminiProvider(gemini_settings())
    provider._client = SimpleNamespace(
        chat=SimpleNamespace(completions=FakeCompletions(status_error(openai.AuthenticationError, 401)))
    )
    with pytest.raises(LLMProviderError, match="GEMINI_API_KEY"):
        provider.generate(MESSAGES)

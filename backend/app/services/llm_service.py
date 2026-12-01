"""
Phase 10 — LLM provider.

The rest of the app talks to an `LLMProvider`, never to the OpenAI SDK
directly. Adding another provider (Anthropic, a local model via Ollama, ...)
means writing one more subclass and one more branch in `get_llm_provider()`.

Every provider-specific exception is translated into one of our domain
errors here, so the API returns clear messages:

    missing key            -> 503 LLM_NOT_CONFIGURED
    bad key / no access    -> 502 LLM_ERROR      "authentication failed"
    rate limit             -> 429 LLM_RATE_LIMITED
    no credits / quota     -> 429 LLM_QUOTA_EXCEEDED
    timeout                -> 504 LLM_TIMEOUT
    network / 5xx / other  -> 502 LLM_ERROR
"""

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal, TypedDict

from app.core.config import Settings
from app.core.exceptions import (
    LLMNotConfiguredError,
    LLMProviderError,
    LLMQuotaExceededError,
    LLMRateLimitError,
    LLMTimeoutError,
)

logger = logging.getLogger(__name__)

_QUOTA_MARKERS = {"insufficient_quota", "credit_balance_exhausted"}


class ChatMessage(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass
class LLMResult:
    answer: str
    model: str               # the model that actually answered (as reported by the provider)
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str | None  # "stop" = finished normally, "length" = hit max tokens
    latency_ms: float


class LLMProvider(ABC):
    """What the rest of the app needs from any LLM."""

    name: str
    model: str

    @abstractmethod
    def is_configured(self) -> bool:
        """True if the provider has what it needs (e.g. an API key). Must not call the API."""

    @abstractmethod
    def generate(self, messages: list[ChatMessage]) -> LLMResult:
        """Send the conversation, return the model's reply. Raises only our AppError subclasses."""


class OpenAIProvider(LLMProvider):
    name = "openai"

    def __init__(self, settings: Settings) -> None:
        self.model = settings.openai_model
        self._api_key = settings.openai_api_key.get_secret_value().strip()
        self._temperature = settings.llm_temperature
        self._max_tokens = settings.llm_max_tokens
        self._timeout = settings.llm_timeout_seconds
        self._client = None

    def is_configured(self) -> bool:
        return bool(self._api_key)

    def _get_client(self):
        if self._client is None:
            import openai

            # max_retries: the SDK retries connection errors, 429s and 5xx
            # responses with exponential backoff before raising.
            self._client = openai.OpenAI(api_key=self._api_key, max_retries=2, timeout=self._timeout)
        return self._client

    def generate(self, messages: list[ChatMessage]) -> LLMResult:
        if not self.is_configured():
            raise LLMNotConfiguredError()
        import openai

        started = time.perf_counter()
        try:
            response = self._get_client().chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self._temperature,          # low = factual, repeatable answers
                max_completion_tokens=self._max_tokens,  # cap on the ANSWER length
            )
        except openai.AuthenticationError as exc:
            raise self._error(exc, LLMProviderError("LLM authentication failed — check OPENAI_API_KEY."))
        except openai.PermissionDeniedError as exc:
            raise self._error(exc, LLMProviderError(f"This API key has no access to the model '{self.model}'."))
        except openai.NotFoundError as exc:
            raise self._error(exc, LLMProviderError(f"The model '{self.model}' was not found. Check OPENAI_MODEL."))
        except openai.RateLimitError as exc:
            # 429 means either "too many requests" (wait and retry) or "out of
            # credit" (waiting won't help). Observed for real in Dec 2026:
            # code="credit_balance_exhausted", type="insufficient_quota";
            # older responses used code="insufficient_quota". Check both fields.
            markers = {getattr(exc, "code", None), getattr(exc, "type", None)}
            if markers & _QUOTA_MARKERS:
                raise self._error(exc, LLMQuotaExceededError())
            raise self._error(exc, LLMRateLimitError())
        except openai.APITimeoutError as exc:  # must come before APIConnectionError (its parent class)
            raise self._error(exc, LLMTimeoutError())
        except openai.APIConnectionError as exc:
            raise self._error(exc, LLMProviderError("Could not reach the LLM provider. Check the network connection."))
        except openai.BadRequestError as exc:
            raise self._error(exc, LLMProviderError(f"The LLM rejected the request: {exc.message}"))
        except openai.APIError as exc:  # 5xx and anything else from the SDK
            raise self._error(exc, LLMProviderError())

        choice = response.choices[0]
        usage = response.usage
        result = LLMResult(
            answer=(choice.message.content or "").strip(),
            model=response.model,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            finish_reason=choice.finish_reason,
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
        )
        logger.info(
            "llm_call_completed",
            extra={
                "provider": self.name,
                "model": result.model,
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "finish_reason": result.finish_reason,
                "latency_ms": result.latency_ms,
            },
        )
        if result.finish_reason == "length":
            logger.warning("llm_answer_truncated", extra={"max_tokens": self._max_tokens})
        return result

    def _error(self, exc: Exception, mapped: Exception) -> Exception:
        # The provider's message goes to the logs (it may contain request IDs
        # useful for debugging), never the API key.
        logger.warning(
            "llm_call_failed",
            extra={"provider": self.name, "model": self.model, "error_type": type(exc).__name__, "error": str(exc)},
        )
        return mapped


def get_llm_provider(settings: Settings) -> LLMProvider:
    """Choose the provider from LLM_PROVIDER. One branch per supported provider."""
    if settings.llm_provider == "openai":
        return OpenAIProvider(settings)
    raise LLMNotConfiguredError(f"Unknown LLM_PROVIDER '{settings.llm_provider}'.")

"""LLM client (architecture §7.3).

Deliberately narrow: builds the request, applies the retry policy, and returns
raw text. Parsing and validation are a separate concern, which is what lets the
rest of the engine be tested without network access. Named provider-neutrally
(`call_llm`) so swapping providers touches this module only.
"""

from __future__ import annotations

import logging
import time

from groq import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    Groq,
    InternalServerError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
)

from src.config import Settings, get_settings

log = logging.getLogger(__name__)

JSON_OBJECT_FORMAT = {"type": "json_object"}

# Retried with backoff: transient, and the same request may well succeed next
# time. On Groq's free tier 429 is a steady-state response, not an exception.
RETRYABLE = (RateLimitError, InternalServerError, APITimeoutError, APIConnectionError)


class LLMError(Exception):
    """Base for every failure this module raises."""


class ModelNotFoundError(LLMError):
    """The configured model id does not exist (edge case 4.7a).

    Raised rather than routed to the fallback: a retired id fails every call
    forever, and silently degrading would make a dead id indistinguishable from
    an outage. Groq retired roughly ten ids during 2026, so this is a live risk
    rather than a theoretical one.
    """


class AuthenticationFailedError(LLMError):
    """The key is missing, invalid, or revoked (edge case 4.4)."""


class EmptyResponseError(LLMError):
    """Reasoning tokens consumed the whole budget (edge case 4.7d).

    `gpt-oss` emits reasoning tokens that count against `max_tokens` but never
    appear in `content`, so an undersized budget returns an empty string with
    `finish_reason="length"` and no error. Retrying the identical request fails
    identically, so this is raised with the actual fix in the message.
    """


class LLMRequestError(LLMError):
    """A 4xx that retrying cannot fix (edge case 4.3)."""


class LLMUnavailableError(LLMError):
    """Every retryable attempt was exhausted (edge case 4.6)."""


def build_client(settings: Settings | None = None) -> Groq:
    """A Groq client with SDK-level retries disabled.

    `max_retries=0` because this module implements its own backoff: the SDK's
    silent retries would multiply against ours and make the attempt count in the
    logs meaningless.
    """
    settings = settings or get_settings()
    return Groq(
        api_key=settings.groq_api_key,
        timeout=settings.request_timeout,
        max_retries=0,
    )


def verify_model(client: Groq, model: str) -> bool:
    """Whether `model` is currently served. One extra API call, so opt-in.

    Used by the smoke script rather than on every request: a model id does not
    change between calls within a run, and paying a round trip per request to
    re-confirm it would be waste.
    """
    try:
        return model in {m.id for m in client.models.list().data}
    except AuthenticationError as exc:
        raise AuthenticationFailedError("GROQ_API_KEY rejected by the API") from exc


def _mentions_response_format(exc: BadRequestError) -> bool:
    """Whether a 400 is complaining about `response_format` specifically.

    Checks the structured body as well as the rendered string: the SDK includes
    the body in `str(exc)` today, but relying on that alone makes the check
    hostage to the SDK's formatting.
    """
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict) and "response_format" in str(error.get("message", "")):
            return True
    return "response_format" in str(exc)


def _retry_after_seconds(exc: Exception) -> float | None:
    """The server's own `retry-after`, in seconds, when it sent one.

    Groq's free tier limits tokens per minute, and a TPM overrun comes back
    asking for a 12-second wait. Pure exponential backoff from 0.5s cannot
    satisfy that in the attempt budget, so every retry is guaranteed to fail --
    observed live. Reading the header is what makes the 429 path functional
    rather than decorative.
    """
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    raw = headers.get("retry-after") or headers.get("x-ratelimit-reset-tokens")
    if raw is None:
        return None
    try:
        return float(str(raw).rstrip("s"))
    except ValueError:
        return None


def _salvage_failed_generation(exc: BadRequestError) -> str | None:
    """Pull the model's output out of a `json_validate_failed` 400.

    With `response_format` set, Groq validates the JSON before returning it. A
    reasoning model that spends its whole budget before emitting content then
    produces an **empty** `failed_generation`, and the call fails as a 400
    rather than returning empty content -- so the token-exhaustion case looks
    like a malformed request unless this is unpacked. Found live: the same
    starved budget returns empty content on a plain call but a 400 here.

    Returns the salvaged text, or None when this is not that error. An empty
    `failed_generation` raises `EmptyResponseError`, because there is nothing to
    salvage and retrying unchanged cannot help.
    """
    body = getattr(exc, "body", None)
    if not isinstance(body, dict):
        return None
    error = body.get("error")
    if not isinstance(error, dict) or error.get("code") != "json_validate_failed":
        return None

    generation = (error.get("failed_generation") or "").strip()
    if not generation:
        raise EmptyResponseError(
            "Model produced no content before hitting the token limit, so the "
            "server had nothing to validate. Reasoning tokens consumed the whole "
            "max_tokens budget. Raise MAX_TOKENS or lower REASONING_EFFORT; "
            "retrying unchanged will fail the same way."
        ) from exc
    return generation


def _extract_content(response) -> str:
    choice = response.choices[0]
    content = (choice.message.content or "").strip()
    if not content and choice.finish_reason == "length":
        usage = getattr(response, "usage", None)
        raise EmptyResponseError(
            "Model returned no content and stopped at the token limit: reasoning "
            f"tokens consumed the whole max_tokens budget "
            f"({getattr(usage, 'completion_tokens', '?')} completion tokens used). "
            "Raise MAX_TOKENS or lower REASONING_EFFORT; retrying unchanged will "
            "fail the same way."
        )
    return content


def call_llm(
    messages: list[dict],
    *,
    settings: Settings | None = None,
    client: Groq | None = None,
    use_response_format: bool = True,
) -> str:
    """Send `messages` and return the raw response text.

    Retries `429`/`5xx`/timeouts with exponential backoff; never retries other
    `4xx`, which signal a malformed request that retrying only delays. A single
    exception: a `400` naming `response_format` is retried once without the
    parameter, so a model swap to an id lacking structured-output support
    degrades to prompt-level JSON instructions rather than failing outright
    (edge case 4.7b).
    """
    settings = settings or get_settings()
    client = client or build_client(settings)
    response_format = JSON_OBJECT_FORMAT if use_response_format else None

    last_error: Exception | None = None
    for attempt in range(1, settings.max_attempts + 1):
        try:
            kwargs = dict(
                model=settings.model,
                messages=messages,
                temperature=settings.temperature,
                max_tokens=settings.max_tokens,
                reasoning_effort=settings.reasoning_effort,
            )
            if response_format is not None:
                kwargs["response_format"] = response_format
            response = client.chat.completions.create(**kwargs)
            return _extract_content(response)

        except NotFoundError as exc:
            raise ModelNotFoundError(
                f"Model {settings.model!r} was not found. Groq retires ids "
                "frequently; check https://console.groq.com/docs/deprecations "
                "and update MODEL."
            ) from exc

        except (AuthenticationError, PermissionDeniedError) as exc:
            # Loud in logs even though the caller still degrades to fallback.
            log.error("Groq rejected the API key: %s", exc)
            raise AuthenticationFailedError(
                "GROQ_API_KEY is missing, invalid, or revoked."
            ) from exc

        except BadRequestError as exc:
            salvaged = _salvage_failed_generation(exc)
            if salvaged is not None:
                # Groq validated the JSON server-side and rejected it, but the
                # model's actual output is in `failed_generation`. Returning it
                # lets the parser's corrective retry handle a malformed reply we
                # have already paid for, instead of discarding it.
                log.warning("Server-side JSON validation failed; salvaging output")
                return salvaged
            if use_response_format and _mentions_response_format(exc):
                log.warning(
                    "Model %r rejected response_format; retrying without it",
                    settings.model,
                )
                return call_llm(
                    messages,
                    settings=settings,
                    client=client,
                    use_response_format=False,
                )
            raise LLMRequestError(f"Groq rejected the request: {exc}") from exc

        except RETRYABLE as exc:
            last_error = exc
            if attempt == settings.max_attempts:
                break

            requested = _retry_after_seconds(exc)
            delay = settings.backoff_seconds * (2 ** (attempt - 1))
            if requested is not None:
                if requested > settings.max_backoff_seconds:
                    # Waiting it out would block the UI longer than the degraded
                    # answer is worth; fail fast to the deterministic path.
                    log.warning(
                        "%s asks for %.1fs, over the %.1fs cap; failing fast to "
                        "fallback", type(exc).__name__, requested,
                        settings.max_backoff_seconds,
                    )
                    break
                delay = max(delay, requested)

            log.warning(
                "%s on attempt %d/%d; retrying in %.1fs",
                type(exc).__name__, attempt, settings.max_attempts, delay,
            )
            time.sleep(delay)

    raise LLMUnavailableError(
        f"Groq unreachable after {settings.max_attempts} attempts: {last_error}"
    ) from last_error

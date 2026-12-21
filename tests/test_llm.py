"""LLM client retry policy and error classification (architecture §7.3)."""

import httpx
import pytest
from groq import (
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    NotFoundError,
    RateLimitError,
)

from src.config import Settings
from src.engine.llm import (
    AuthenticationFailedError,
    EmptyResponseError,
    LLMRequestError,
    LLMUnavailableError,
    ModelNotFoundError,
    call_llm,
)

MESSAGES = [{"role": "user", "content": "hi"}]


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    """Keep the retry tests instant; the delay itself is asserted separately."""
    monkeypatch.setattr("src.engine.llm.time.sleep", lambda _: None)


@pytest.fixture
def settings(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    return Settings(_env_file=None, max_attempts=3, backoff_seconds=0.5)


def _response(status: int, headers: dict | None = None) -> httpx.Response:
    return httpx.Response(
        status_code=status,
        headers=headers or {},
        request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"),
    )


def api_error(cls, status, body=None, headers=None):
    return cls("boom", response=_response(status, headers), body=body)


class FakeClient:
    """Minimal stand-in: yields queued outcomes, counting calls."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0
        self.kwargs = []

        client = self

        class _Completions:
            def create(self, **kwargs):
                client.calls += 1
                client.kwargs.append(kwargs)
                outcome = client.outcomes.pop(0)
                if isinstance(outcome, Exception):
                    raise outcome
                return outcome

        self.chat = type("Chat", (), {"completions": _Completions()})()


def ok(content="{}", finish_reason="stop", completion_tokens=10):
    message = type("Msg", (), {"content": content})()
    choice = type("Choice", (), {"message": message, "finish_reason": finish_reason})()
    usage = type("Usage", (), {"completion_tokens": completion_tokens})()
    return type("Resp", (), {"choices": [choice], "usage": usage})()


# ---------------------------------------------------------------------------
# Retryable classes -- edge cases 4.1, 4.2, 4.5
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "error",
    [
        api_error(RateLimitError, 429),
        api_error(InternalServerError, 500),
        api_error(InternalServerError, 503),
        APITimeoutError(request=httpx.Request("POST", "https://api.groq.com/x")),
    ],
)
def test_transient_failures_are_retried_then_succeed(settings, error):
    client = FakeClient(error, ok('{"ok": true}'))
    assert call_llm(MESSAGES, settings=settings, client=client) == '{"ok": true}'
    assert client.calls == 2


def test_retries_stop_at_the_attempt_limit(settings):
    """Edge case 4.6: exhaustion raises one clear error, not an endless loop."""
    client = FakeClient(*[api_error(RateLimitError, 429) for _ in range(3)])
    with pytest.raises(LLMUnavailableError, match="after 3 attempts"):
        call_llm(MESSAGES, settings=settings, client=client)
    assert client.calls == 3


def test_backoff_grows_exponentially(settings, monkeypatch):
    delays = []
    monkeypatch.setattr("src.engine.llm.time.sleep", delays.append)
    client = FakeClient(*[api_error(InternalServerError, 500) for _ in range(3)])
    with pytest.raises(LLMUnavailableError):
        call_llm(MESSAGES, settings=settings, client=client)
    assert delays == [0.5, 1.0]


def test_server_retry_after_overrides_a_shorter_backoff(settings, monkeypatch):
    """Groq's TPM limiter asks for far longer than exponential backoff gives."""
    delays = []
    monkeypatch.setattr("src.engine.llm.time.sleep", delays.append)
    client = FakeClient(
        api_error(RateLimitError, 429, headers={"retry-after": "3"}), ok('{"a":1}')
    )
    call_llm(MESSAGES, settings=settings, client=client)
    assert delays == [3.0]


def test_retry_after_beyond_the_cap_fails_fast_instead_of_blocking(settings, monkeypatch):
    """A 12s wait is worse UX than an immediate dataset-ranked answer."""
    delays = []
    monkeypatch.setattr("src.engine.llm.time.sleep", delays.append)
    client = FakeClient(api_error(RateLimitError, 429, headers={"retry-after": "12.2"}))
    with pytest.raises(LLMUnavailableError):
        call_llm(MESSAGES, settings=settings, client=client)
    assert delays == []
    assert client.calls == 1


def test_unparseable_retry_after_falls_back_to_exponential(settings, monkeypatch):
    delays = []
    monkeypatch.setattr("src.engine.llm.time.sleep", delays.append)
    client = FakeClient(
        api_error(RateLimitError, 429, headers={"retry-after": "soon"}), ok('{"a":1}')
    )
    call_llm(MESSAGES, settings=settings, client=client)
    assert delays == [0.5]


# ---------------------------------------------------------------------------
# Non-retryable classes -- edge cases 4.3, 4.4, 4.7a
# ---------------------------------------------------------------------------


def test_bad_request_is_not_retried(settings):
    """Edge case 4.3: retrying a deterministic client error masks the real bug."""
    client = FakeClient(api_error(BadRequestError, 400))
    with pytest.raises(LLMRequestError):
        call_llm(MESSAGES, settings=settings, client=client)
    assert client.calls == 1


@pytest.mark.parametrize("status", [401, 403])
def test_auth_failures_are_not_retried_and_are_distinct(settings, status):
    """Edge case 4.4: a revoked key must be loud and distinguishable."""
    client = FakeClient(api_error(AuthenticationError, status))
    with pytest.raises(AuthenticationFailedError):
        call_llm(MESSAGES, settings=settings, client=client)
    assert client.calls == 1


def test_retired_model_id_raises_an_attributable_error(settings):
    """Edge case 4.7a: must not read like an outage."""
    client = FakeClient(api_error(NotFoundError, 404))
    with pytest.raises(ModelNotFoundError, match="deprecations"):
        call_llm(MESSAGES, settings=settings, client=client)
    assert client.calls == 1


def test_unsupported_response_format_retries_without_it(settings):
    """Edge case 4.7b: degrade to prompt-level JSON rather than failing."""
    client = FakeClient(
        api_error(BadRequestError, 400, body={"error": {"message": "response_format unsupported"}}),
        ok('{"a": 1}'),
    )
    assert call_llm(MESSAGES, settings=settings, client=client) == '{"a": 1}'
    assert "response_format" in client.kwargs[0]
    assert "response_format" not in client.kwargs[1]


# ---------------------------------------------------------------------------
# Empty and salvaged responses -- edge cases 4.7, 4.7d
# ---------------------------------------------------------------------------


def test_empty_content_at_the_token_limit_raises_with_the_fix(settings):
    """Edge case 4.7d: the plain-call shape of reasoning-token exhaustion."""
    client = FakeClient(ok(content="", finish_reason="length", completion_tokens=16))
    with pytest.raises(EmptyResponseError, match="MAX_TOKENS"):
        call_llm(MESSAGES, settings=settings, client=client)


def test_empty_json_validate_failed_raises_as_token_exhaustion(settings):
    """The `response_format` shape of the same failure, found live.

    With `response_format` set, Groq validates server-side and a starved
    reasoning budget returns a 400 with an empty `failed_generation` rather than
    empty content -- so it would otherwise read as a malformed request.
    """
    client = FakeClient(
        api_error(
            BadRequestError, 400,
            body={"error": {"code": "json_validate_failed", "failed_generation": ""}},
        )
    )
    with pytest.raises(EmptyResponseError, match="token limit"):
        call_llm(MESSAGES, settings=settings, client=client)


def test_non_empty_failed_generation_is_salvaged_for_the_parser(settings):
    """We already paid for the tokens; let the corrective retry use them."""
    client = FakeClient(
        api_error(
            BadRequestError, 400,
            body={
                "error": {
                    "code": "json_validate_failed",
                    "failed_generation": '{"summary": "truncated"',
                }
            },
        )
    )
    assert call_llm(MESSAGES, settings=settings, client=client) == '{"summary": "truncated"'
    assert client.calls == 1


def test_empty_content_with_a_normal_stop_is_returned_for_the_parser(settings):
    """Edge case 4.7: the call succeeded, so it is a parse failure, not an outage."""
    client = FakeClient(ok(content="", finish_reason="stop"))
    assert call_llm(MESSAGES, settings=settings, client=client) == ""


# ---------------------------------------------------------------------------
# Request shape
# ---------------------------------------------------------------------------


def test_config_values_reach_the_request(settings):
    client = FakeClient(ok('{"a":1}'))
    call_llm(MESSAGES, settings=settings, client=client)
    sent = client.kwargs[0]
    assert sent["model"] == settings.model
    assert sent["max_tokens"] == settings.max_tokens
    assert sent["temperature"] == settings.temperature
    assert sent["reasoning_effort"] == settings.reasoning_effort
    assert sent["response_format"] == {"type": "json_object"}

import pytest
from pydantic import ValidationError

from src.config import Settings


def test_missing_api_key_fails_loudly(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValidationError) as exc_info:
        Settings(_env_file=None)
    assert "groq_api_key" in str(exc_info.value).lower()


def test_empty_api_key_rejected(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_defaults_match_architecture(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    settings = Settings(_env_file=None)

    assert settings.model == "openai/gpt-oss-120b"
    assert settings.temperature == 0.3
    # 4096, not 1500: gpt-oss reasoning tokens count against max_tokens without
    # appearing in `content`, and a measured 20-candidate request needs 1,530 at
    # reasoning_effort="medium" -- the old default truncated it to an empty string.
    assert settings.max_tokens == 4096
    assert settings.reasoning_effort == "low"
    assert settings.max_candidates == 20
    assert settings.max_recommendations == 5
    assert settings.min_candidates == 5
    assert settings.vote_prior == 100
    assert settings.budget_quantiles == (0.33, 0.66)
    assert settings.fuzzy_threshold == 85
    # Absolute, and anchored to the repo root: see the comment on
    # DEFAULT_PARQUET_PATH. Asserted as a suffix so the check does not depend on
    # where the checkout lives.
    assert settings.parquet_path.is_absolute()
    assert settings.parquet_path.as_posix().endswith(
        "data/processed/restaurants.parquet"
    )


def test_vote_prior_must_be_positive(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("VOTE_PRIOR", "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)

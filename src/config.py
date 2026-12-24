from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

# Duplicated as module constants so ingestion can run without an API key,
# which Settings requires.
#
# Anchored to the repository root rather than left relative. A relative path is
# resolved against the process working directory, which is the repo root only
# by convention: a serverless invocation, a test run from a subdirectory or a
# systemd unit can all start elsewhere, and the failure is a confusing
# "run scripts/ingest.py" on a dataset that is sitting right there.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PARQUET_PATH = PROJECT_ROOT / "data" / "processed" / "restaurants.parquet"
DEFAULT_BUDGET_QUANTILES = (0.33, 0.66)

DATASET_ID = "ManikaSaini/zomato-restaurant-recommendation"

# Tag derivation rules (architecture §5.4).
FAMILY_FRIENDLY_TYPES = frozenset({"Casual Dining", "Family Restaurant", "Fine Dining"})
QUICK_SERVICE_TYPES = frozenset({"Quick Bites", "Takeaway", "Delivery", "Food Court"})
# Nightlife venues. "Bar" and "Club" alone would cover only 336 of the 588
# nightlife rows in the ingested data; a pub, a lounge and a microbrewery are
# the same night out in this dataset, and Bangalore's scene is mostly filed
# under Pub (119) and Microbrewery (50), so excluding them would answer "party"
# with a thin and oddly-shaped list.
PARTY_TYPES = frozenset({"Bar", "Pub", "Club", "Lounge", "Microbrewery"})
HIGHLY_RATED_MIN_RATING = 4.5
HIGHLY_RATED_MIN_VOTES = 500

# Filtering engine (architecture §7.1). Duplicated as module constants for the
# same reason as the paths above: filtering is pure and must be testable, and
# importable, without an API key.
BUDGET_TIERS: tuple[str, ...] = ("low", "medium", "high")
DEFAULT_MAX_CANDIDATES = 20
DEFAULT_MIN_CANDIDATES = 5
DEFAULT_MAX_RECOMMENDATIONS = 5

# Prompt budget (architecture §7.2). A measured 20-candidate shortlist bills
# ~2,100 input tokens; 6000 leaves room for an unusually verbose shortlist while
# still catching a gross blowup, such as a serializer field leak.
DEFAULT_MAX_PROMPT_TOKENS = 6000
DEFAULT_FUZZY_THRESHOLD = 85
DEFAULT_VOTE_PRIOR = 100

# Relaxation rung 3 lowers min_rating in these steps, never past the floor.
RATING_RELAX_STEP = 0.5
RATING_FLOOR = 3.0

# LLM client (architecture §7.3).
DEFAULT_REQUEST_TIMEOUT = 30.0
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_BACKOFF_SECONDS = 0.5
# Honour `retry-after` only up to this long. Groq's free tier answers a TPM
# overrun with a 12s+ wait; blocking a UI request that long is worse than
# returning dataset-ranked results immediately.
DEFAULT_MAX_BACKOFF_SECONDS = 8.0


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    groq_api_key: str = Field(min_length=1)

    # Groq retires model ids frequently; check
    # https://console.groq.com/docs/deprecations before trusting this default.
    model: str = "openai/gpt-oss-120b"
    # Groq accepts the OpenAI temperature range of 0-2.
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)

    # gpt-oss is a reasoning model: it emits reasoning tokens that count against
    # max_tokens but never appear in `content`. Measured on a real 20-candidate
    # request (2,103 input tokens): 757 output tokens at effort=low, 1,530 at
    # medium, 2,708 at high -- so the former default of 1,500 truncated the
    # response at medium effort. 4096 leaves headroom at any effort.
    max_tokens: int = Field(default=4096, gt=0)
    # low produced the same valid, fully-grounded 5-recommendation JSON as
    # medium for roughly a third of the output tokens.
    reasoning_effort: Literal["low", "medium", "high"] = "low"

    max_candidates: int = Field(default=DEFAULT_MAX_CANDIDATES, gt=0)
    max_recommendations: int = Field(default=DEFAULT_MAX_RECOMMENDATIONS, gt=0)
    min_candidates: int = Field(default=DEFAULT_MIN_CANDIDATES, gt=0)

    # gt=0 keeps the Bayesian denominator (votes + vote_prior) non-zero.
    vote_prior: int = Field(default=DEFAULT_VOTE_PRIOR, gt=0)
    budget_quantiles: tuple[float, float] = DEFAULT_BUDGET_QUANTILES
    fuzzy_threshold: int = Field(default=DEFAULT_FUZZY_THRESHOLD, ge=0, le=100)
    max_prompt_tokens: int = Field(default=DEFAULT_MAX_PROMPT_TOKENS, gt=0)

    # Hard timeout so a hung call cannot hang the Streamlit UI.
    request_timeout: float = Field(default=DEFAULT_REQUEST_TIMEOUT, gt=0)
    # Total attempts, not retries: 3 means one call plus two backoff retries.
    max_attempts: int = Field(default=DEFAULT_MAX_ATTEMPTS, ge=1)
    backoff_seconds: float = Field(default=DEFAULT_BACKOFF_SECONDS, ge=0)
    max_backoff_seconds: float = Field(default=DEFAULT_MAX_BACKOFF_SECONDS, ge=0)

    parquet_path: Path = DEFAULT_PARQUET_PATH


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def try_get_settings() -> Settings | None:
    """`Settings`, or None when the only thing missing is the API key.

    The UI has to keep working without a key: Phase 4's deterministic fallback
    is the documented behaviour for a rejected key (architecture §9), and a
    *missing* key is the same situation reached a step earlier -- but
    `Settings()` raises before any of that logic runs, so the app would die on
    import instead of degrading. Returning None lets the pipeline treat the two
    identically.

    Any other validation error is re-raised. Substituting a placeholder key for,
    say, a malformed `MAX_TOKENS` would hide a real configuration error behind a
    fallback that looks like a provider outage.
    """
    try:
        return get_settings()
    except ValidationError as exc:
        offending = {str(error["loc"][0]) for error in exc.errors() if error["loc"]}
        if offending == {"groq_api_key"}:
            return None
        raise

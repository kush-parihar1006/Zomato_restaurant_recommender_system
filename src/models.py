from typing import Literal

from pydantic import BaseModel, Field

BudgetTier = Literal["low", "medium", "high"]


class UserPreferences(BaseModel):
    location: str | None = None
    budget: BudgetTier | None = None
    cuisine: str | None = None
    min_rating: float = Field(default=0.0, ge=0.0, le=5.0)
    extras: list[str] = Field(default_factory=list)


class Restaurant(BaseModel):
    name: str
    address: str
    location: str
    cuisines: list[str]
    rest_types: list[str]
    dish_liked: list[str]
    service_types: list[str]
    cost_for_two: float
    # None when cost_for_two is unknown: an unpriced restaurant must never
    # claim a tier it was never bucketed into.
    budget_tier: BudgetTier | None
    rating: float | None
    votes: int
    tags: list[str]


class Recommendation(BaseModel):
    """What the model returns for one restaurant, before enrichment.

    `id` is the candidate's position in the shortlist, echoed back by the model.
    It exists because restaurant names are not unique: 8 of 30 sampled
    shortlists contained a repeated name (chain outlets such as Truffles and
    Barbeque Nation), and some share a neighbourhood while differing in rating
    and price. Grounding and value-overwrite by name alone would silently join
    to the wrong outlet. Optional rather than required so a model that omits it
    degrades to name matching instead of failing validation outright.
    """

    id: int | None = None
    name: str
    cuisine: str
    rating: float | None
    cost_for_two: float | None
    explanation: str = Field(min_length=1, max_length=400)


class RecommendationResponse(BaseModel):
    summary: str
    recommendations: list[Recommendation] = Field(min_length=1, max_length=5)


class EnrichedRecommendation(Recommendation):
    """A recommendation after Phase 4 re-joins the authoritative dataset values.

    Architecture §6 does not name this model; §7.4 step 4 requires re-joining
    `address`, `location` and `service_types` for display, and they have to land
    somewhere. Keeping it separate from `Recommendation` means the wire schema
    the model is validated against stays exactly as specified.
    """

    address: str
    location: str
    service_types: list[str]
    votes: int
    budget_tier: BudgetTier | None
    tags: list[str]


class RecommendationResult(BaseModel):
    """What the pipeline hands to the UI.

    `source` is what lets Phase 5 label fallback results honestly instead of
    passing a templated explanation off as AI-written (edge case 4.19).
    """

    summary: str
    recommendations: list[EnrichedRecommendation]
    relaxations: list[str] = Field(default_factory=list)
    source: Literal["llm", "fallback"] = "llm"

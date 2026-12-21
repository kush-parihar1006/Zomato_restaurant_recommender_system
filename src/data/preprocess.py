import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_BUDGET_QUANTILES,
    FAMILY_FRIENDLY_TYPES,
    HIGHLY_RATED_MIN_RATING,
    HIGHLY_RATED_MIN_VOTES,
    PARTY_TYPES,
    QUICK_SERVICE_TYPES,
)

EXPECTED_RAW_COLUMNS = frozenset(
    {
        "url",
        "address",
        "name",
        "online_order",
        "book_table",
        "rate",
        "votes",
        "phone",
        "location",
        "rest_type",
        "dish_liked",
        "cuisines",
        "approx_cost(for two people)",
        "reviews_list",
        "menu_item",
        "listed_in(type)",
        "listed_in(city)",
    }
)

COLUMNS_TO_DROP = ["reviews_list", "menu_item", "phone", "listed_in(city)"]

COLUMN_RENAMES = {
    "rate": "rating",
    "rest_type": "rest_types",
    "approx_cost(for two people)": "cost_for_two",
    "listed_in(type)": "service_type",
}

SERVING_COLUMNS = [
    "name",
    "address",
    "location",
    "cuisines",
    "rest_types",
    "dish_liked",
    "service_types",
    "cost_for_two",
    "budget_tier",
    "rating",
    "votes",
    "tags",
    "online_order",
    "book_table",
]


def validate_raw_columns(columns) -> None:
    missing = EXPECTED_RAW_COLUMNS - set(columns)
    if missing:
        raise ValueError(
            f"Source dataset is missing expected column(s): {sorted(missing)}. "
            "The upstream schema may have changed; update EXPECTED_RAW_COLUMNS "
            "and the cleaning steps before re-running ingestion."
        )


def parse_rating(series: pd.Series) -> pd.Series:
    """'4.1/5' -> 4.1; 'NEW', '-', missing -> NaN (never 0.0)."""
    text = series.astype("string").str.strip()
    left = text.str.split("/").str[0].str.strip()
    return pd.to_numeric(left, errors="coerce")


def parse_cost(series: pd.Series) -> pd.Series:
    """'1,200' -> 1200.0. Every comma must go, not just the first."""
    text = series.astype("string").str.strip()
    return pd.to_numeric(text.str.replace(",", "", regex=False), errors="coerce")


def parse_yes_no(series: pd.Series) -> pd.Series:
    """'No' is a non-empty string and therefore truthy — compare explicitly."""

    def to_bool(value) -> bool:
        return pd.notna(value) and str(value).strip().casefold() == "yes"

    return series.map(to_bool).astype(bool)


def split_list(series: pd.Series) -> pd.Series:
    text = series.astype("string").fillna("")
    return text.map(lambda raw: [t.strip() for t in raw.split(",") if t.strip()])


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """One row per restaurant, with service types gathered rather than dropped."""
    df = df.copy()

    # Every row's url carries a unique ?context=<token>, so the raw string is
    # distinct per row and useless as an identity key until the query is cut.
    url = df["url"].astype("string").str.strip().str.split("?").str[0]
    synthetic = url.isna() | (url == "")
    if synthetic.any():
        name = df["name"].astype("string").fillna("")
        address = df["address"].astype("string").fillna("")
        url = url.mask(synthetic, "synthetic::" + name + "::" + address)
    df["url"] = url

    service_types = df.groupby("url", sort=False)["service_type"].apply(
        lambda s: sorted({v.strip() for v in s.dropna() if str(v).strip()})
    )

    # keep="first" on conflicting scalars across a restaurant's duplicate rows
    # is a deliberate choice, not a reconciliation attempt.
    deduped = df.drop_duplicates(subset="url", keep="first").set_index("url")
    deduped["service_types"] = service_types
    return deduped.drop(columns="service_type").reset_index(drop=True)


def derive_budget_tier(
    cost: pd.Series, quantiles: tuple[float, float] = DEFAULT_BUDGET_QUANTILES
) -> tuple[pd.Series, dict[str, float]]:
    low_cut = cost.quantile(quantiles[0])
    high_cut = cost.quantile(quantiles[1])

    tier = pd.Series(pd.NA, index=cost.index, dtype="object")
    known = cost.notna()
    tier[known & (cost <= low_cut)] = "low"
    tier[known & (cost > low_cut) & (cost <= high_cut)] = "medium"
    tier[known & (cost > high_cut)] = "high"

    cuts = {"low_max": float(low_cut), "medium_max": float(high_cut)}
    return tier.astype("string"), cuts


def derive_tags(df: pd.DataFrame) -> pd.Series:
    def tags_for(row) -> list[str]:
        types = set(row["rest_types"])
        tags = []
        if row["book_table"] and types & FAMILY_FRIENDLY_TYPES:
            tags.append("family-friendly")
        if (types & QUICK_SERVICE_TYPES) or row["online_order"]:
            tags.append("quick service")
        if "Fine Dining" in types:
            tags.append("fine dining")
        if any("Cafe" in t or "Café" in t for t in types):
            tags.append("cafe")
        if types & PARTY_TYPES:
            tags.append("party")
        rating = row["rating"]
        if (
            pd.notna(rating)
            and rating >= HIGHLY_RATED_MIN_RATING
            and row["votes"] >= HIGHLY_RATED_MIN_VOTES
        ):
            tags.append("highly rated")
        return tags

    return df.apply(tags_for, axis=1)


MOJIBAKE_MAX_ROUNDS = 10


def repair_mojibake(value: str) -> str:
    """Undo repeated UTF-8-read-as-Latin-1 round trips in the source data.

    The raw CSV carries multiply-mojibaked text: "Caf\u00e9" arrives as
    ``'Caf\u00c3\\x83\u00c2\\x83\u00c3\\x83\u00c2\\x82...\u00c2\u00a9'`` after four
    bad round trips. Affects 38 names and 3 addresses out of 12,453 -- small, but
    these are strings shown directly to the user and sent to the model, so they
    cannot be left garbled.

    Safe to run on clean text. A correctly-encoded "Caf\u00e9" encodes to Latin-1
    as ``b'Caf\\xe9'``, which is not valid UTF-8, so the decode fails and the
    original is returned unchanged. Text outside Latin-1 entirely (any non-Latin
    script) fails at the encode step for the same reason. The function is
    therefore idempotent, which matters because ingestion is re-runnable.
    """
    for _ in range(MOJIBAKE_MAX_ROUNDS):
        try:
            repaired = value.encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return value
        if repaired == value:
            return value
        value = repaired
    return value


def repair_text(df: pd.DataFrame) -> pd.DataFrame:
    """Apply `repair_mojibake` across every free-text column."""
    df = df.copy()
    for column in ("name", "address", "location"):
        df[column] = df[column].map(
            lambda v: v if pd.isna(v) else repair_mojibake(str(v))
        )
    for column in ("cuisines", "rest_types", "dish_liked"):
        df[column] = df[column].map(
            lambda xs: [repair_mojibake(str(x)) for x in (xs if xs is not None else [])]
        )
    return df


LIST_COLUMNS = ("cuisines", "rest_types", "dish_liked", "service_types", "tags")
TEXT_COLUMNS = ("name", "address", "location", "budget_tier")


def _to_float(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce").astype("Float64")
    return pd.Series(numeric.to_numpy(dtype="float64", na_value=np.nan), index=series.index)


def normalize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Arrow-backed dtypes survive a Parquet write but not the read back."""
    df = df.copy()

    # Built from a Python list so pandas cannot re-infer an Arrow list dtype,
    # which .map()/.astype() would otherwise restore.
    for column in LIST_COLUMNS:
        values = [[] if v is None else [str(x) for x in v] for v in df[column]]
        df[column] = pd.Series(values, index=df.index, dtype=object)
    for column in TEXT_COLUMNS:
        values = [None if pd.isna(v) else str(v) for v in df[column]]
        df[column] = pd.Series(values, index=df.index, dtype=object)

    df["cost_for_two"] = _to_float(df["cost_for_two"])
    df["rating"] = _to_float(df["rating"])
    df["votes"] = _to_float(df["votes"]).fillna(0).astype("int64")
    df["online_order"] = df["online_order"].astype(bool)
    df["book_table"] = df["book_table"].astype(bool)

    return df


def preprocess(
    raw: pd.DataFrame, quantiles: tuple[float, float] = DEFAULT_BUDGET_QUANTILES
) -> tuple[pd.DataFrame, dict[str, float]]:
    df = raw.drop(columns=[c for c in COLUMNS_TO_DROP if c in raw.columns])
    df = df.rename(columns=COLUMN_RENAMES)

    df["rating"] = parse_rating(df["rating"])
    df["cost_for_two"] = parse_cost(df["cost_for_two"])
    df["online_order"] = parse_yes_no(df["online_order"])
    df["book_table"] = parse_yes_no(df["book_table"])
    for column in ("cuisines", "rest_types", "dish_liked"):
        df[column] = split_list(df[column])

    # Before dedup: `name` and `address` feed the synthetic identity key for
    # rows with no url, so they must be repaired first or two spellings of the
    # same restaurant could key differently.
    df = repair_text(df)

    df = deduplicate(df)

    df["budget_tier"], cuts = derive_budget_tier(df["cost_for_two"], quantiles)
    df["tags"] = derive_tags(df)

    return normalize_dtypes(df[SERVING_COLUMNS]).reset_index(drop=True), cuts

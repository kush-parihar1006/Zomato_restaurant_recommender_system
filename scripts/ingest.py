"""Build data/processed/restaurants.parquet from the Hugging Face source dataset."""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DEFAULT_BUDGET_QUANTILES, DEFAULT_PARQUET_PATH
from src.data.loader import load_raw, write_parquet
from src.data.preprocess import parse_cost, parse_rating, preprocess

log = logging.getLogger("ingest")

RAW_ROW_COUNT = 51_717
NUMERIC_NO_COMMA = r"^\s*\d+(\.\d+)?\s*$"


def check_output_file(path: Path) -> tuple[bool, str]:
    if not path.exists():
        return False, "file was not written"
    mb = path.stat().st_size / 1_048_576
    return mb < 10, f"{mb:.2f} MB (expected single-digit MB)"


def check_row_count(clean: pd.DataFrame) -> tuple[bool, str]:
    rows = len(clean)
    detail = f"{rows:,} restaurants from {RAW_ROW_COUNT:,} raw rows"
    return 500 <= rows < RAW_ROW_COUNT // 2, detail


def check_cost_parsing(raw: pd.DataFrame) -> tuple[bool, str]:
    """A plain numeric cost must survive the comma-strip unchanged."""
    text = raw["approx_cost(for two people)"].astype("string")
    plain = text.str.match(NUMERIC_NO_COMMA, na=False)
    parsed = parse_cost(text[plain])
    bad = int(parsed.isna().sum())
    return bad == 0, f"{bad} NaN among {int(plain.sum()):,} comma-free numeric costs"


def check_comma_costs(raw: pd.DataFrame) -> tuple[bool, str]:
    """The headline hazard: four-figure costs must not become NaN."""
    text = raw["approx_cost(for two people)"].astype("string")
    commas = text.str.contains(",", na=False)
    if not commas.any():
        return True, "no comma-formatted costs in source"
    parsed = parse_cost(text[commas])
    bad = int(parsed.isna().sum())
    return bad == 0, f"{bad} NaN among {int(commas.sum()):,} comma-formatted costs"


def check_rating_sentinels(raw: pd.DataFrame) -> tuple[bool, str]:
    text = raw["rate"].astype("string").str.strip()
    sentinel = text.isin(["NEW", "-"])
    if not sentinel.any():
        return True, "no NEW/- sentinels in source"
    parsed = parse_rating(text[sentinel])
    all_nan = bool(parsed.isna().all())
    zeros = int((parsed == 0.0).sum())
    return all_nan and zeros == 0, f"{int(sentinel.sum()):,} sentinels -> NaN, {zeros} became 0.0"


def check_budget_tiers(clean: pd.DataFrame) -> tuple[bool, str]:
    share = clean["budget_tier"].value_counts(normalize=True, dropna=True)
    present = {"low", "medium", "high"} <= set(share.index)
    balanced = bool((share >= 0.15).all()) if present else False
    detail = ", ".join(f"{tier}={share.get(tier, 0):.0%}" for tier in ("low", "medium", "high"))
    unpriced = int(clean["budget_tier"].isna().sum())
    return present and balanced, f"{detail} ({unpriced} unpriced)"


def check_dedup(clean: pd.DataFrame) -> tuple[bool, str]:
    """Zomato lists a handful of outlets twice under different urls with
    different ratings; url-keyed dedup cannot merge those without picking a
    winner, so a small residual is expected rather than a failure."""
    residual = int(clean.duplicated(subset=["name", "location", "address"]).sum())
    share = residual / len(clean)
    chains = int(clean.duplicated(subset=["name", "location"]).sum())
    return share < 0.01, f"{residual} same-address re-listings ({share:.2%}), {chains} chain outlets"


def run_checks(raw: pd.DataFrame, clean: pd.DataFrame, path: Path) -> bool:
    checks = [
        ("output file size", check_output_file(path)),
        ("row count after dedup", check_row_count(clean)),
        ("plain numeric costs parse", check_cost_parsing(raw)),
        ("comma costs parse", check_comma_costs(raw)),
        ("rating sentinels -> NaN", check_rating_sentinels(raw)),
        ("budget tier balance", check_budget_tiers(clean)),
        ("dedup integrity", check_dedup(clean)),
    ]

    print("\nExit criteria")
    print("-" * 72)
    for name, (passed, detail) in checks:
        print(f"  [{'PASS' if passed else 'FAIL'}]  {name:<26} {detail}")
    print("-" * 72)
    return all(passed for _, (passed, _) in checks)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_PARQUET_PATH)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")

    log.info("Downloading source dataset (first run fetches ~574 MB)...")
    raw = load_raw()
    log.info("Raw: %s rows x %s columns", f"{len(raw):,}", len(raw.columns))

    log.info("Cleaning, deduplicating, deriving tiers and tags...")
    clean, cuts = preprocess(raw, DEFAULT_BUDGET_QUANTILES)
    log.info("Clean: %s restaurants x %s columns", f"{len(clean):,}", len(clean.columns))
    log.info("Budget cuts: low <= %(low_max).0f < medium <= %(medium_max).0f < high", cuts)

    write_parquet(clean, cuts, args.out)
    log.info("Wrote %s", args.out)

    return 0 if run_checks(raw, clean, args.out) else 1


if __name__ == "__main__":
    raise SystemExit(main())

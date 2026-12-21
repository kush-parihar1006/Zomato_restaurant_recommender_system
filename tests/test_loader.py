import pandas as pd
import pytest

from src.data.loader import get_budget_cuts, get_restaurants, write_parquet
from src.data.preprocess import SERVING_COLUMNS, normalize_dtypes


def _clean_frame() -> pd.DataFrame:
    return normalize_dtypes(
        pd.DataFrame(
            [
                {
                    "name": "Jalsa",
                    "address": "942, 21st Main Road",
                    "location": "Banashankari",
                    "cuisines": ["North Indian", "Chinese"],
                    "rest_types": ["Casual Dining"],
                    "dish_liked": ["Pasta"],
                    "service_types": ["Buffet", "Dining"],
                    "cost_for_two": 800.0,
                    "budget_tier": "high",
                    "rating": 4.1,
                    "votes": 775,
                    "tags": ["family-friendly"],
                    "online_order": True,
                    "book_table": True,
                },
                {
                    "name": "Sparse Diner",
                    "address": "Unknown",
                    "location": "Jayanagar",
                    "cuisines": [],
                    "rest_types": [],
                    "dish_liked": [],
                    "service_types": ["Dining"],
                    "cost_for_two": float("nan"),
                    "budget_tier": None,
                    "rating": float("nan"),
                    "votes": 0,
                    "tags": [],
                    "online_order": False,
                    "book_table": False,
                },
            ]
        )[SERVING_COLUMNS]
    )


def test_parquet_round_trip_preserves_python_lists(tmp_path):
    """Arrow-backed list dtypes write fine but break pandas on read back."""
    path = tmp_path / "restaurants.parquet"
    write_parquet(_clean_frame(), {"low_max": 300.0, "medium_max": 500.0}, path)

    back = get_restaurants(path)

    assert list(back.columns) == SERVING_COLUMNS
    assert back.loc[0, "cuisines"] == ["North Indian", "Chinese"]
    assert back.loc[0, "service_types"] == ["Buffet", "Dining"]
    assert back.loc[1, "cuisines"] == []


def test_parquet_round_trip_preserves_missing_values(tmp_path):
    path = tmp_path / "restaurants.parquet"
    write_parquet(_clean_frame(), {"low_max": 300.0, "medium_max": 500.0}, path)

    back = get_restaurants(path)

    assert pd.isna(back.loc[1, "rating"])
    assert pd.isna(back.loc[1, "cost_for_two"])
    assert back.loc[1, "budget_tier"] is None
    assert back.loc[0, "budget_tier"] == "high"


def test_budget_cuts_survive_in_parquet_metadata(tmp_path):
    path = tmp_path / "restaurants.parquet"
    write_parquet(_clean_frame(), {"low_max": 300.0, "medium_max": 500.0}, path)

    assert get_budget_cuts(path) == {"low_max": 300.0, "medium_max": 500.0}


def test_missing_parquet_names_the_fix(tmp_path):
    with pytest.raises(FileNotFoundError, match="scripts/ingest.py"):
        get_restaurants(tmp_path / "absent.parquet")

import numpy as np
import pandas as pd
import pytest

from src.data.preprocess import (
    SERVING_COLUMNS,
    deduplicate,
    derive_budget_tier,
    derive_tags,
    parse_cost,
    parse_rating,
    parse_yes_no,
    preprocess,
    repair_mojibake,
    repair_text,
    split_list,
    validate_raw_columns,
)


# --- rate parsing (edge cases 1.1-1.5) -------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("4.1/5", 4.1),
        ("5/5", 5.0),
        ("0/5", 0.0),
        ("4.1 /5", 4.1),
        ("4.1/ 5", 4.1),
        ("  3.7/5  ", 3.7),
    ],
)
def test_rating_parses_real_values(raw, expected):
    assert parse_rating(pd.Series([raw])).iloc[0] == pytest.approx(expected)


@pytest.mark.parametrize("sentinel", ["NEW", "-", None, np.nan])
def test_rating_sentinels_become_nan_never_zero(sentinel):
    result = parse_rating(pd.Series([sentinel])).iloc[0]
    assert pd.isna(result)


def test_rating_sentinel_mixed_with_real_values():
    result = parse_rating(pd.Series(["4.1/5", "NEW", "-", None, "3.9/5"]))
    assert result.tolist()[0] == pytest.approx(4.1)
    assert result.tolist()[4] == pytest.approx(3.9)
    assert result.isna().sum() == 3


# --- cost parsing (edge cases 1.6-1.9) -------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("500", 500.0),
        ("1,200", 1200.0),
        ("1,20,000", 120000.0),
        ("  800  ", 800.0),
        ("2,500", 2500.0),
    ],
)
def test_cost_strips_every_comma(raw, expected):
    assert parse_cost(pd.Series([raw])).iloc[0] == pytest.approx(expected)


@pytest.mark.parametrize("missing", ["", None, np.nan])
def test_cost_missing_becomes_nan(missing):
    assert pd.isna(parse_cost(pd.Series([missing])).iloc[0])


def test_high_budget_tier_survives_comma_strip():
    """The failure this guards: every four-figure cost silently becoming NaN."""
    costs = parse_cost(pd.Series(["1,200", "1,500", "2,000", "900"]))
    assert costs.notna().all()
    assert costs.max() == pytest.approx(2000.0)


# --- boolean mapping (edge cases 1.10-1.12) --------------------------------


def test_no_maps_to_false_not_truthy_string():
    """bool('No') is True in Python — the map must override that."""
    assert bool(parse_yes_no(pd.Series(["No"])).iloc[0]) is False


def test_yes_maps_to_true():
    assert bool(parse_yes_no(pd.Series(["Yes"])).iloc[0]) is True


@pytest.mark.parametrize("variant,expected", [("yes", True), ("NO", False), ("YES", True)])
def test_yes_no_is_case_insensitive(variant, expected):
    assert bool(parse_yes_no(pd.Series([variant])).iloc[0]) is expected


@pytest.mark.parametrize("missing", ["", None, np.nan, "maybe"])
def test_unrecognized_yes_no_defaults_to_false(missing):
    assert bool(parse_yes_no(pd.Series([missing])).iloc[0]) is False


def test_yes_no_column_is_real_bool_dtype():
    """A NaN left in a boolean column breaks &/| filter composition later."""
    result = parse_yes_no(pd.Series(["Yes", "No", None]))
    assert result.dtype == bool
    assert result.isna().sum() == 0


# --- list splitting (edge cases 1.13-1.16) ---------------------------------


def test_multi_value_splits_and_strips():
    result = split_list(pd.Series(["North Indian, Mughlai, Chinese"])).iloc[0]
    assert result == ["North Indian", "Mughlai", "Chinese"]


def test_single_value_becomes_one_element_list_not_characters():
    assert split_list(pd.Series(["Chinese"])).iloc[0] == ["Chinese"]


@pytest.mark.parametrize("empty", ["", None, np.nan])
def test_empty_becomes_empty_list(empty):
    assert split_list(pd.Series([empty])).iloc[0] == []


def test_double_and_trailing_commas_drop_empty_tokens():
    assert split_list(pd.Series(["North Indian,,Chinese,"])).iloc[0] == [
        "North Indian",
        "Chinese",
    ]


# --- deduplication (edge cases 1.18-1.21) ----------------------------------


def _dup_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "url": ["http://z.com/jalsa", "http://z.com/jalsa", "http://z.com/spice"],
            "name": ["Jalsa", "Jalsa", "Spice Elephant"],
            "address": ["942, 21st Main", "942, 21st Main", "2nd Floor, 80 Feet"],
            "location": ["Banashankari", "Banashankari", "Banashankari"],
            "service_type": ["Buffet", "Dining", "Buffet"],
            "rating": [4.1, 4.1, 4.1],
        }
    )


def test_duplicate_rows_collapse_and_gather_service_types():
    result = deduplicate(_dup_frame())
    assert len(result) == 2
    jalsa = result[result["name"] == "Jalsa"].iloc[0]
    assert jalsa["service_types"] == ["Buffet", "Dining"]


def test_service_type_column_replaced_by_list_column():
    result = deduplicate(_dup_frame())
    assert "service_type" not in result.columns
    assert "service_types" in result.columns


def test_chain_outlets_with_same_name_stay_distinct():
    """Different url means a different outlet, even at the same name+location."""
    frame = pd.DataFrame(
        {
            "url": ["http://z.com/truffles-1", "http://z.com/truffles-2"],
            "name": ["Truffles", "Truffles"],
            "address": ["Ground Floor, 4th Block", "22, St Marks Road"],
            "location": ["Koramangala", "Koramangala"],
            "service_type": ["Cafes", "Delivery"],
            "rating": [4.7, 4.6],
        }
    )
    assert len(deduplicate(frame)) == 2


def test_tracking_token_stripped_before_dedup():
    """Each row's url ends in a unique ?context=<token>; raw urls never collide."""
    frame = pd.DataFrame(
        {
            "url": [
                "https://www.zomato.com/bangalore/jalsa-banashankari?context=eyJzZSI6AAA",
                "https://www.zomato.com/bangalore/jalsa-banashankari?context=eyJzZSI6BBB",
            ],
            "name": ["Jalsa", "Jalsa"],
            "address": ["942, 21st Main", "942, 21st Main"],
            "location": ["Banashankari", "Banashankari"],
            "service_type": ["Buffet", "Dining"],
            "rating": [4.1, 4.1],
        }
    )
    result = deduplicate(frame)
    assert len(result) == 1
    assert result.iloc[0]["service_types"] == ["Buffet", "Dining"]


def test_null_url_row_is_not_silently_dropped():
    """groupby drops NaN keys by default, which would delete this restaurant."""
    frame = pd.DataFrame(
        {
            "url": [None, "http://z.com/spice"],
            "name": ["Mystery Cafe", "Spice Elephant"],
            "address": ["12 Main Rd", "2nd Floor, 80 Feet"],
            "location": ["Jayanagar", "Banashankari"],
            "service_type": ["Cafes", "Buffet"],
            "rating": [4.0, 4.1],
        }
    )
    result = deduplicate(frame)
    assert len(result) == 2
    assert "Mystery Cafe" in result["name"].tolist()


# --- budget tiers (edge cases 1.22-1.23) -----------------------------------


def test_budget_tiers_split_into_three_buckets():
    cost = pd.Series([100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0])
    tier, cuts = derive_budget_tier(cost)
    assert set(tier.dropna()) == {"low", "medium", "high"}
    assert cuts["low_max"] < cuts["medium_max"]


def test_unpriced_restaurant_gets_no_tier():
    """An unknown cost must never claim 'low budget'."""
    cost = pd.Series([100.0, 500.0, np.nan, 900.0])
    tier, _ = derive_budget_tier(cost)
    assert pd.isna(tier.iloc[2])


def test_identical_costs_degrade_without_crashing():
    tier, cuts = derive_budget_tier(pd.Series([500.0] * 10))
    assert tier.notna().all()
    assert cuts["low_max"] == cuts["medium_max"] == 500.0


# --- tags (edge cases 1.24-1.25) -------------------------------------------


def _tag_row(**overrides) -> pd.DataFrame:
    base = {
        "rest_types": ["Casual Dining"],
        "book_table": True,
        "online_order": False,
        "rating": 4.0,
        "votes": 100,
    }
    return pd.DataFrame([{**base, **overrides}])


def test_family_friendly_requires_both_booking_and_type():
    assert "family-friendly" in derive_tags(_tag_row()).iloc[0]
    assert "family-friendly" not in derive_tags(_tag_row(book_table=False)).iloc[0]


def test_quick_service_from_either_type_or_online_order():
    assert "quick service" in derive_tags(_tag_row(rest_types=["Quick Bites"])).iloc[0]
    assert "quick service" in derive_tags(_tag_row(online_order=True)).iloc[0]


def test_highly_rated_needs_both_rating_and_vote_floor():
    assert "highly rated" in derive_tags(_tag_row(rating=4.6, votes=800)).iloc[0]
    assert "highly rated" not in derive_tags(_tag_row(rating=4.6, votes=12)).iloc[0]


def test_party_tag_covers_every_nightlife_type():
    """Bar and Club alone would miss most of Bangalore's nightlife.

    Pub (119 rows), Lounge (83) and Microbrewery (50) outnumber Club (6) in the
    ingested data, so a "party" tag limited to the two literal words would
    answer the request with a thin, oddly-shaped list.
    """
    for rest_type in ("Bar", "Pub", "Club", "Lounge", "Microbrewery"):
        assert "party" in derive_tags(_tag_row(rest_types=[rest_type])).iloc[0], rest_type


def test_party_tag_is_not_applied_to_ordinary_restaurants():
    assert "party" not in derive_tags(_tag_row(rest_types=["Quick Bites"])).iloc[0]
    assert "party" not in derive_tags(_tag_row(rest_types=["Casual Dining"])).iloc[0]


def test_a_bar_can_also_be_family_friendly():
    """Tags are independent signals, not a single category (cf. 1.25)."""
    tags = derive_tags(
        _tag_row(rest_types=["Bar", "Casual Dining"], book_table=True)
    ).iloc[0]
    assert {"party", "family-friendly"} <= set(tags)


def test_unrated_restaurant_does_not_crash_tag_derivation():
    assert "highly rated" not in derive_tags(_tag_row(rating=np.nan)).iloc[0]


def test_empty_rest_types_yields_no_type_based_tags():
    tags = derive_tags(_tag_row(rest_types=[])).iloc[0]
    assert "family-friendly" not in tags
    assert "fine dining" not in tags


def test_tags_are_not_mutually_exclusive():
    tags = derive_tags(
        _tag_row(rest_types=["Fine Dining"], book_table=True, rating=4.9, votes=2000)
    ).iloc[0]
    assert {"family-friendly", "fine dining", "highly rated"} <= set(tags)


# --- schema guard (edge case 1.28) -----------------------------------------


def test_missing_upstream_column_fails_fast_by_name():
    with pytest.raises(ValueError, match="cuisines"):
        validate_raw_columns(["url", "name", "rate"])


def test_full_expected_schema_passes():
    from src.data.preprocess import EXPECTED_RAW_COLUMNS

    validate_raw_columns(list(EXPECTED_RAW_COLUMNS))


# --- end-to-end over a hazard-laden frame (edge case X.1) ------------------


def _raw_fixture() -> pd.DataFrame:
    rows = [
        {
            "url": "http://z.com/jalsa",
            "address": "942, 21st Main Road",
            "name": "Jalsa",
            "online_order": "Yes",
            "book_table": "Yes",
            "rate": "4.1/5",
            "votes": 775,
            "phone": "080 42297555",
            "location": "Banashankari",
            "rest_type": "Casual Dining",
            "dish_liked": "Pasta, Lunch Buffet, Masala Papad",
            "cuisines": "North Indian, Mughlai, Chinese",
            "approx_cost(for two people)": "800",
            "reviews_list": "x" * 500,
            "menu_item": "[]",
            "listed_in(type)": "Buffet",
            "listed_in(city)": "Banashankari",
        },
        {  # same restaurant, second service type
            "url": "http://z.com/jalsa",
            "address": "942, 21st Main Road",
            "name": "Jalsa",
            "online_order": "Yes",
            "book_table": "Yes",
            "rate": "4.1/5",
            "votes": 775,
            "phone": "080 42297555",
            "location": "Banashankari",
            "rest_type": "Casual Dining",
            "dish_liked": "Pasta, Lunch Buffet, Masala Papad",
            "cuisines": "North Indian, Mughlai, Chinese",
            "approx_cost(for two people)": "800",
            "reviews_list": "x" * 500,
            "menu_item": "[]",
            "listed_in(type)": "Dining",
            "listed_in(city)": "Banashankari",
        },
        {  # comma cost + unrated
            "url": "http://z.com/newplace",
            "address": "5th Block",
            "name": "New Place",
            "online_order": "No",
            "book_table": "No",
            "rate": "NEW",
            "votes": 0,
            "phone": "n/a",
            "location": "Koramangala",
            "rest_type": "Quick Bites",
            "dish_liked": "",
            "cuisines": "Italian",
            "approx_cost(for two people)": "1,200",
            "reviews_list": "",
            "menu_item": "[]",
            "listed_in(type)": "Delivery",
            "listed_in(city)": "Koramangala",
        },
        {  # maximally sparse row
            "url": "http://z.com/sparse",
            "address": "Unknown",
            "name": "Sparse Diner",
            "online_order": None,
            "book_table": None,
            "rate": "-",
            "votes": 0,
            "phone": None,
            "location": "Jayanagar",
            "rest_type": "",
            "dish_liked": None,
            "cuisines": "",
            "approx_cost(for two people)": None,
            "reviews_list": None,
            "menu_item": None,
            "listed_in(type)": "Dining",
            "listed_in(city)": "Jayanagar",
        },
    ]
    return pd.DataFrame(rows)


def test_preprocess_end_to_end_shape_and_columns():
    clean, cuts = preprocess(_raw_fixture())

    assert list(clean.columns) == SERVING_COLUMNS
    assert len(clean) == 3  # four raw rows, Jalsa collapsed
    assert set(cuts) == {"low_max", "medium_max"}


def test_preprocess_drops_heavy_and_pii_columns():
    clean, _ = preprocess(_raw_fixture())
    for dropped in ("reviews_list", "menu_item", "phone", "listed_in(city)", "url"):
        assert dropped not in clean.columns


def test_preprocess_handles_every_hazard_in_one_pass():
    clean, _ = preprocess(_raw_fixture())
    by_name = clean.set_index("name")

    jalsa = by_name.loc["Jalsa"]
    assert jalsa["service_types"] == ["Buffet", "Dining"]
    assert jalsa["cuisines"] == ["North Indian", "Mughlai", "Chinese"]
    assert jalsa["rating"] == pytest.approx(4.1)
    assert bool(jalsa["book_table"]) is True

    new_place = by_name.loc["New Place"]
    assert new_place["cost_for_two"] == pytest.approx(1200.0)
    assert pd.isna(new_place["rating"])
    assert bool(new_place["online_order"]) is False

    sparse = by_name.loc["Sparse Diner"]
    assert pd.isna(sparse["rating"])
    assert pd.isna(sparse["cost_for_two"])
    assert pd.isna(sparse["budget_tier"])
    assert sparse["cuisines"] == []
    assert sparse["dish_liked"] == []
    assert bool(sparse["book_table"]) is False


# ---------------------------------------------------------------------------
# Mojibake repair -- corruption present in the source CSV, not introduced here
# ---------------------------------------------------------------------------


class TestMojibakeRepair:
    @pytest.mark.parametrize("rounds", [1, 2, 3, 4, 5])
    def test_repairs_any_depth_of_round_trip(self, rounds):
        """The raw CSV carries four stacked round trips; repair must not care.

        Built by applying the corruption forward rather than pasting a literal,
        so the test states the property instead of a transcription.
        """
        corrupted = "Caf\u00e9 Down The Alley"
        for _ in range(rounds):
            corrupted = corrupted.encode("utf-8").decode("latin-1")
        assert repair_mojibake(corrupted) == "Caf\u00e9 Down The Alley"

    def test_repairs_a_single_round_trip(self):
        assert repair_mojibake("Caf\u00c3\u00a9") == "Caf\u00e9"

    def test_leaves_clean_ascii_untouched(self):
        assert repair_mojibake("Truffles") == "Truffles"

    def test_leaves_correctly_encoded_accents_untouched(self):
        """"Cafe" with a real e-acute encodes to Latin-1 but is not valid UTF-8."""
        assert repair_mojibake("Caf\u00e9") == "Caf\u00e9"

    def test_leaves_non_latin_scripts_untouched(self):
        """Devanagari cannot encode to Latin-1 at all, so repair is a no-op."""
        assert repair_mojibake("\u0915\u0948\u092b\u0947") == "\u0915\u0948\u092b\u0947"

    def test_is_idempotent(self):
        """Ingestion is re-runnable, so repair must not degrade on a second pass."""
        once = repair_mojibake("Caf\u00c3\u00a9")
        assert repair_mojibake(once) == once

    def test_terminates_on_a_pathological_input(self):
        """A bounded loop, so no input can spin forever."""
        assert isinstance(repair_mojibake("\u00c3" * 400), str)

    def test_repair_text_covers_names_addresses_and_list_columns(self):
        df = pd.DataFrame(
            {
                "name": ["Caf\u00c3\u00a9 One"],
                "address": ["12 Caf\u00c3\u00a9 Road"],
                "location": ["Indiranagar"],
                "cuisines": [["Caf\u00c3\u00a9", "Italian"]],
                "rest_types": [["Cafe"]],
                "dish_liked": [["Cr\u00c3\u00a8me Brulee"]],
            }
        )
        out = repair_text(df)
        assert out["name"].iloc[0] == "Caf\u00e9 One"
        assert out["address"].iloc[0] == "12 Caf\u00e9 Road"
        assert out["cuisines"].iloc[0] == ["Caf\u00e9", "Italian"]
        assert out["dish_liked"].iloc[0] == ["Cr\u00e8me Brulee"]

    def test_repair_text_tolerates_missing_values(self):
        df = pd.DataFrame(
            {
                "name": [None], "address": [np.nan], "location": ["BTM"],
                "cuisines": [None], "rest_types": [[]], "dish_liked": [["Idli"]],
            }
        )
        out = repair_text(df)
        assert out["cuisines"].iloc[0] == []

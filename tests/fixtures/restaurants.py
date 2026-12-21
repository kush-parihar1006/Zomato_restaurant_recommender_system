"""Hand-built 25-row fixture in Phase 1's *output* shape.

Reused by Phases 2-5. Phase 2 filters a cleaned frame, so each Phase 1 hazard
appears here as the value ingestion produces, not as the raw string:

* ``"NEW"`` rating      -> New Leaf Bistro, ``rating=NaN``, ``votes=0``
* comma-formatted cost  -> Barbeque Nation, ``cost_for_two=1200.0``
* duplicate-url pair    -> Barbeque Nation, two aggregated ``service_types``
* multi-cuisine row     -> Curry Leaf, ``["North Indian", "Chinese"]``
* unpriced restaurant   -> Shiro Lounge, ``cost_for_two=NaN``, no tier

The neighbourhood spread is deliberate: nine Koramangala rows across the bare
value and six blocks exercise prefix expansion, and Basavanagudi holds no
``high``-tier restaurant so a high-budget query there must climb the ladder.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.preprocess import SERVING_COLUMNS, normalize_dtypes

NAN = float("nan")

# name, location, cuisines, rest_types, dish_liked, service_types,
# cost_for_two, budget_tier, rating, votes, tags, online_order, book_table
_ROWS: list[dict] = [
    # --- Koramangala: bare value plus blocks (prefix expansion) -------------
    dict(
        name="Tuscan Table", location="Koramangala 5th Block",
        cuisines=["Italian", "Continental"], rest_types=["Casual Dining"],
        dish_liked=["Wood Fired Pizza", "Tiramisu"], service_types=["Dine-out"],
        cost_for_two=450.0, budget_tier="medium", rating=4.3, votes=1820,
        tags=["family-friendly"], online_order=True, book_table=True,
    ),
    dict(
        name="Pasta Republic", location="Koramangala 5th Block",
        cuisines=["Italian"], rest_types=["Quick Bites"],
        dish_liked=["Alfredo Pasta"], service_types=["Delivery"],
        cost_for_two=280.0, budget_tier="low", rating=4.1, votes=640,
        tags=["quick service"], online_order=True, book_table=False,
    ),
    dict(
        name="Nonna's Kitchen", location="Koramangala 1st Block",
        cuisines=["Italian", "Pizza"], rest_types=["Fine Dining"],
        dish_liked=["Truffle Risotto", "Burrata"], service_types=["Dine-out"],
        cost_for_two=1400.0, budget_tier="high", rating=4.6, votes=2400,
        tags=["fine dining", "highly rated", "family-friendly"],
        online_order=False, book_table=True,
    ),
    dict(
        name="Olive & Vine", location="Koramangala",
        cuisines=["Italian", "Mediterranean"], rest_types=["Casual Dining"],
        dish_liked=["Lasagne"], service_types=["Dine-out"],
        cost_for_two=500.0, budget_tier="medium", rating=4.0, votes=310,
        tags=["family-friendly"], online_order=True, book_table=True,
    ),
    dict(
        name="Brew Lane", location="Koramangala 4th Block",
        cuisines=["Cafe", "Continental"], rest_types=["Cafe"],
        dish_liked=["Cold Brew", "Cheesecake"], service_types=["Cafes"],
        cost_for_two=400.0, budget_tier="medium", rating=4.2, votes=1100,
        tags=["cafe"], online_order=True, book_table=False,
    ),
    # Dosa Point and Chaat Corner share rating and votes exactly, so their
    # Bayesian scores are identical -- the tie-break case (edge case 2.17).
    dict(
        name="Dosa Point", location="Koramangala 6th Block",
        cuisines=["South Indian"], rest_types=["Quick Bites"],
        dish_liked=["Masala Dosa"], service_types=["Delivery"],
        cost_for_two=150.0, budget_tier="low", rating=3.9, votes=200,
        tags=["quick service"], online_order=True, book_table=False,
    ),
    dict(
        name="Chaat Corner", location="Koramangala 7th Block",
        cuisines=["North Indian", "Street Food"], rest_types=["Quick Bites"],
        dish_liked=["Pani Puri"], service_types=["Delivery"],
        cost_for_two=150.0, budget_tier="low", rating=3.9, votes=200,
        tags=["quick service"], online_order=True, book_table=False,
    ),
    dict(
        name="The Grand Palate", location="Koramangala 8th Block",
        cuisines=["Continental", "European"], rest_types=["Fine Dining"],
        dish_liked=["Lamb Shank"], service_types=["Dine-out"],
        cost_for_two=1600.0, budget_tier="high", rating=4.7, votes=3100,
        tags=["fine dining", "highly rated"], online_order=False, book_table=True,
    ),
    # The "NEW" listing: no rating, no votes (edge cases 1.1 / 2.11).
    dict(
        name="New Leaf Bistro", location="Koramangala 3rd Block",
        cuisines=["Continental"], rest_types=["Casual Dining"],
        dish_liked=[], service_types=["Dine-out"],
        cost_for_two=420.0, budget_tier="medium", rating=NAN, votes=0,
        tags=[], online_order=True, book_table=False,
    ),
    # --- Indiranagar --------------------------------------------------------
    dict(
        name="Bella Napoli", location="Indiranagar",
        cuisines=["Italian"], rest_types=["Fine Dining"],
        dish_liked=["Margherita"], service_types=["Dine-out"],
        cost_for_two=900.0, budget_tier="high", rating=4.4, votes=980,
        tags=["fine dining"], online_order=False, book_table=True,
    ),
    # Lists "North Indian" and "Chinese" separately: a query for "Indo-Chinese"
    # must NOT match this row (edge case 2.7).
    dict(
        name="Curry Leaf", location="Indiranagar",
        cuisines=["North Indian", "Chinese"], rest_types=["Casual Dining"],
        dish_liked=["Butter Chicken", "Hakka Noodles"], service_types=["Delivery"],
        cost_for_two=480.0, budget_tier="medium", rating=4.1, votes=870,
        tags=["family-friendly"], online_order=True, book_table=False,
    ),
    dict(
        name="Sip & Bite", location="Indiranagar",
        cuisines=["Cafe", "Desserts"], rest_types=["Cafe"],
        dish_liked=["Brownie"], service_types=["Cafes"],
        cost_for_two=250.0, budget_tier="low", rating=3.7, votes=420,
        tags=["cafe", "quick service"], online_order=True, book_table=False,
    ),
    # Comma-formatted cost in the raw data, plus two service_types aggregated
    # from a duplicate-url pair (edge cases 1.6 / 1.19).
    dict(
        name="Barbeque Nation", location="Indiranagar",
        cuisines=["North Indian", "BBQ"], rest_types=["Casual Dining"],
        dish_liked=["Grilled Prawns", "Kulfi"], service_types=["Buffet", "Dine-out"],
        cost_for_two=1200.0, budget_tier="high", rating=4.5, votes=2900,
        tags=["family-friendly", "highly rated"], online_order=False, book_table=True,
    ),
    # --- Jayanagar (typo target for "jaynagar") -----------------------------
    dict(
        name="Udupi Sagar", location="Jayanagar",
        cuisines=["South Indian"], rest_types=["Quick Bites"],
        dish_liked=["Idli", "Filter Coffee"], service_types=["Delivery"],
        cost_for_two=200.0, budget_tier="low", rating=4.0, votes=1500,
        tags=["quick service", "family-friendly"], online_order=True, book_table=False,
    ),
    dict(
        name="Spice Route", location="Jayanagar",
        cuisines=["Thai", "Asian"], rest_types=["Casual Dining"],
        dish_liked=["Green Curry"], service_types=["Dine-out"],
        cost_for_two=460.0, budget_tier="medium", rating=4.2, votes=660,
        tags=[], online_order=True, book_table=True,
    ),
    # --- Basavanagudi: deliberately no `high` tier (edge case 2.9) ----------
    dict(
        name="Vidyarthi Mess", location="Basavanagudi",
        cuisines=["South Indian"], rest_types=["Quick Bites"],
        dish_liked=["Benne Dosa"], service_types=["Dine-out"],
        cost_for_two=160.0, budget_tier="low", rating=4.5, votes=2800,
        tags=["quick service"], online_order=False, book_table=False,
    ),
    dict(
        name="Garden Tiffins", location="Basavanagudi",
        cuisines=["South Indian", "Chaat"], rest_types=["Quick Bites"],
        dish_liked=["Rava Idli"], service_types=["Delivery"],
        cost_for_two=180.0, budget_tier="low", rating=3.8, votes=340,
        tags=["quick service"], online_order=True, book_table=False,
    ),
    dict(
        name="Mavalli Rooms", location="Basavanagudi",
        cuisines=["North Indian"], rest_types=["Casual Dining"],
        dish_liked=["Paneer Tikka"], service_types=["Dine-out"],
        cost_for_two=380.0, budget_tier="medium", rating=4.1, votes=520,
        tags=["family-friendly"], online_order=True, book_table=True,
    ),
    # --- Whitefield (typo target for "whitefeild") --------------------------
    dict(
        name="Pizza Verde", location="Whitefield",
        cuisines=["Italian", "Pizza"], rest_types=["Quick Bites"],
        dish_liked=["Pepperoni Pizza"], service_types=["Delivery"],
        cost_for_two=350.0, budget_tier="medium", rating=3.6, votes=150,
        tags=["quick service"], online_order=True, book_table=False,
    ),
    dict(
        name="Dragon Bowl", location="Whitefield",
        cuisines=["Chinese"], rest_types=["Casual Dining"],
        dish_liked=["Kung Pao Chicken"], service_types=["Delivery"],
        cost_for_two=440.0, budget_tier="medium", rating=4.0, votes=910,
        tags=[], online_order=True, book_table=False,
    ),
    # --- Volume, so an unconstrained query exceeds MAX_CANDIDATES ----------
    dict(
        name="Hotel Empire", location="BTM",
        cuisines=["North Indian", "Biryani"], rest_types=["Quick Bites"],
        dish_liked=["Chicken Kebab"], service_types=["Delivery"],
        cost_for_two=300.0, budget_tier="low", rating=4.2, votes=4200,
        tags=["quick service"], online_order=True, book_table=False,
    ),
    dict(
        name="Truffles", location="Richmond Road",
        cuisines=["American", "Burger"], rest_types=["Casual Dining"],
        dish_liked=["Mutton Burger", "Brownie"], service_types=["Dine-out"],
        cost_for_two=480.0, budget_tier="medium", rating=4.6, votes=5100,
        tags=["highly rated", "family-friendly"], online_order=True, book_table=False,
    ),
    dict(
        name="Toit", location="Brigade Road",
        cuisines=["European", "Pizza"], rest_types=["Fine Dining"],
        dish_liked=["Tintin Toit", "Basil Chicken"], service_types=["Dine-out"],
        cost_for_two=1500.0, budget_tier="high", rating=4.7, votes=6200,
        tags=["fine dining", "highly rated"], online_order=False, book_table=True,
    ),
    dict(
        name="Meghana Foods", location="Residency Road",
        cuisines=["Biryani", "Andhra"], rest_types=["Casual Dining"],
        dish_liked=["Boneless Biryani"], service_types=["Delivery"],
        cost_for_two=490.0, budget_tier="medium", rating=4.4, votes=3800,
        tags=["family-friendly"], online_order=True, book_table=False,
    ),
    # Unpriced: no cost, so ingestion never bucketed it into a tier
    # (edge case 1.23 -- `budget_tier` is None, not a guess).
    dict(
        name="Shiro Lounge", location="Vasanth Nagar",
        cuisines=["Asian", "Japanese"], rest_types=["Fine Dining"],
        dish_liked=["Sushi Platter"], service_types=["Dine-out"],
        cost_for_two=NAN, budget_tier=None, rating=4.3, votes=740,
        tags=["fine dining"], online_order=False, book_table=True,
    ),
]


def sample_restaurants() -> pd.DataFrame:
    """The fixture, in exactly the dtypes `get_restaurants()` hands back."""
    df = pd.DataFrame(_ROWS)
    df["address"] = df["name"] + ", " + df["location"] + ", Bengaluru"
    df = df[SERVING_COLUMNS]
    return normalize_dtypes(df).reset_index(drop=True)

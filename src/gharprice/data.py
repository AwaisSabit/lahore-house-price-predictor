"""Load and validate the curated Lahore houses dataset."""

from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "lahore_houses.csv"

COLUMNS = [
    "location",
    "area_marla",
    "area_sqft",
    "price_pkr",
    "utilities",
    "near_airport",
    "near_school",
    "near_bank",
    "year_listed",
]

# Short names people type; "DHA" on its own means DHA Defence.
LOCATION_ALIASES = {
    "dha": "DHA Defence",
    "dha defence": "DHA Defence",
    "bahria": "Bahria Town",
}

OTHER_LOCATION = "Other"


def load_houses(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the curated houses file."""
    return pd.read_csv(path)


def validate_houses(df: pd.DataFrame) -> None:
    """Check the frame has the expected shape and sane values."""
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    if df.empty:
        raise ValueError("The houses file is empty.")
    if df[COLUMNS].isna().any().any():
        raise ValueError("The houses file has missing values.")
    if (df["area_marla"] <= 0).any():
        raise ValueError("Area must be above zero.")
    if (df["price_pkr"] <= 0).any():
        raise ValueError("Price must be above zero.")
    if ((df["utilities"] < 0) | (df["utilities"] > 6)).any():
        raise ValueError("Utilities must be between 0 and 6.")
    if ((df["year_listed"] < 2015) | (df["year_listed"] > 2026)).any():
        raise ValueError("Listing year is outside 2015-2026.")


def known_locations(df: pd.DataFrame) -> list:
    """Named locations in the data, most common first, Other last."""
    counts = df["location"].value_counts()
    named = [loc for loc in counts.index if loc != OTHER_LOCATION]
    return named + ([OTHER_LOCATION] if OTHER_LOCATION in counts.index else [])


def resolve_location(name: str, known: list) -> tuple:
    """Match what the user typed to a known location.

    Returns (canonical_name, matched). Anything unknown becomes "Other"
    with matched False, so the caller can say so plainly.
    """
    cleaned = " ".join(str(name).strip().split())
    lowered = cleaned.lower()
    if lowered in LOCATION_ALIASES:
        return LOCATION_ALIASES[lowered], True
    for loc in known:
        if loc.lower() == lowered:
            return loc, True
    return OTHER_LOCATION, False


def median_price_per_marla(df: pd.DataFrame) -> dict:
    """Median asking price per marla for each location."""
    per_marla = df["price_pkr"] / df["area_marla"]
    return per_marla.groupby(df["location"]).median().to_dict()

"""Feature building: size, location one-hot, utilities, nearby facilities,
listing year. The feature set is the one the real data actually has —
there are no bedroom, bathroom, age or storey columns in the source.
"""

import pandas as pd

NUMERIC_FEATURES = [
    "area_marla",
    "utilities",
    "near_airport",
    "near_school",
    "near_bank",
    "year_listed",
]

# Defaults for a prediction: a fully connected house, listed in the most
# recent year in the data, with the most common nearby facilities.
DEFAULT_YEAR_LISTED = 2023
DEFAULT_UTILITIES = 6
DEFAULT_NEAR_AIRPORT = 2
DEFAULT_NEAR_SCHOOL = 0
DEFAULT_NEAR_BANK = 0

MIN_AREA_MARLA = 0.5
# The training data spans 2–40 marla, so a bigger plot is outside
# what the model has ever seen and is refused rather than guessed.
MAX_AREA_MARLA = 40
MIN_YEAR_LISTED = 2015
MAX_YEAR_LISTED = 2026


def validate_inputs(area_marla: float, utilities: int, near_airport: int,
                    near_school: int, near_bank: int, year_listed: int) -> None:
    """Check one house description; raise ValueError in plain words."""
    if not MIN_AREA_MARLA <= area_marla <= MAX_AREA_MARLA:
        raise ValueError(
            f"Area must be between {MIN_AREA_MARLA} and {MAX_AREA_MARLA} marla.")
    if not 0 <= utilities <= 6:
        raise ValueError("Utilities must be between 0 and 6.")
    for label, value in (("nearby airports", near_airport),
                         ("nearby schools", near_school),
                         ("nearby banks", near_bank)):
        if not 0 <= value <= 5:
            raise ValueError(f"{label} must be between 0 and 5.")
    if not MIN_YEAR_LISTED <= year_listed <= MAX_YEAR_LISTED:
        raise ValueError(
            f"Listing year must be between {MIN_YEAR_LISTED} and "
            f"{MAX_YEAR_LISTED}.")


def build_features(df: pd.DataFrame, feature_columns=None) -> pd.DataFrame:
    """One-hot encode location and return the model-ready frame.

    With feature_columns given, the frame is reindexed to exactly those
    columns (missing ones filled with 0), so a single prediction sees
    the same columns the model was trained on.
    """
    frame = pd.get_dummies(df[NUMERIC_FEATURES + ["location"]],
                           columns=["location"], dtype=float)
    frame.columns = [str(c) for c in frame.columns]
    if feature_columns is not None:
        frame = frame.reindex(columns=feature_columns, fill_value=0.0)
    return frame


def feature_columns_for(df: pd.DataFrame) -> list:
    """The feature column order for a training frame: numeric, then the
    location columns in alphabetical order."""
    frame = build_features(df)
    numeric = [c for c in NUMERIC_FEATURES if c in frame.columns]
    locations = sorted(c for c in frame.columns if c.startswith("location_"))
    return numeric + locations

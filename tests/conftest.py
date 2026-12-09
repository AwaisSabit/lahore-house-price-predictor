"""Shared fixtures: a small slice of the real data and a bundle trained
on it, so model tests stay fast. The full-data numbers are covered by
the CLI run and the committed report, not by unit tests.
"""

from pathlib import Path

import pandas as pd
import pytest

from gharprice.data import load_houses
from gharprice.model import save_bundle, train_all

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "houses_small.csv"


@pytest.fixture(scope="session")
def small_df():
    return load_houses(FIXTURE_PATH)


@pytest.fixture(scope="session")
def small_bundle(small_df, tmp_path_factory):
    bundle = train_all(small_df, n_estimators=10)
    return bundle


@pytest.fixture(scope="session")
def small_bundle_path(small_bundle, tmp_path_factory):
    path = tmp_path_factory.mktemp("models") / "gharprice.joblib"
    save_bundle(small_bundle, path)
    return path


@pytest.fixture()
def tiny_df():
    """A hand-built frame for pure unit tests (no file needed)."""
    return pd.DataFrame({
        "location": ["DHA Defence", "DHA Defence", "Bahria Town",
                     "Bahria Town", "Johar Town"],
        "area_marla": [10.0, 20.0, 10.0, 5.0, 10.0],
        "area_sqft": [2722.5, 5445.0, 2722.5, 1361.25, 2722.5],
        "price_pkr": [40_000_000, 75_000_000, 32_000_000, 16_000_000,
                      30_000_000],
        "utilities": [6, 6, 5, 6, 6],
        "near_airport": [2, 2, 2, 1, 2],
        "near_school": [0, 0, 1, 0, 0],
        "near_bank": [0, 0, 0, 0, 1],
        "year_listed": [2023, 2023, 2022, 2023, 2022],
    })

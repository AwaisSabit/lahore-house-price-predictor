"""Tests for loading and validating the houses dataset."""

import pandas as pd
import pytest

from gharprice.data import (
    COLUMNS,
    DATA_PATH,
    known_locations,
    load_houses,
    median_price_per_marla,
    resolve_location,
    validate_houses,
)


def test_load_real_data_shape():
    df = load_houses()
    assert list(df.columns) == COLUMNS
    assert len(df) == 12_781
    assert df["location"].nunique() == 23


def test_validate_real_data_passes():
    validate_houses(load_houses())


def test_validate_missing_column(tiny_df):
    with pytest.raises(ValueError, match="Missing columns"):
        validate_houses(tiny_df.drop(columns=["price_pkr"]))


def test_validate_empty_frame():
    with pytest.raises(ValueError, match="empty"):
        validate_houses(pd.DataFrame(columns=COLUMNS))


def test_validate_missing_values(tiny_df):
    bad = tiny_df.copy()
    bad.loc[0, "price_pkr"] = None
    with pytest.raises(ValueError, match="missing values"):
        validate_houses(bad)


def test_validate_bad_area(tiny_df):
    bad = tiny_df.copy()
    bad.loc[0, "area_marla"] = 0
    with pytest.raises(ValueError, match="Area must be above zero"):
        validate_houses(bad)


def test_validate_bad_price(tiny_df):
    bad = tiny_df.copy()
    bad.loc[0, "price_pkr"] = -5
    with pytest.raises(ValueError, match="Price must be above zero"):
        validate_houses(bad)


def test_validate_bad_utilities(tiny_df):
    bad = tiny_df.copy()
    bad.loc[0, "utilities"] = 7
    with pytest.raises(ValueError, match="Utilities must be between 0 and 6"):
        validate_houses(bad)


def test_validate_bad_year(tiny_df):
    bad = tiny_df.copy()
    bad.loc[0, "year_listed"] = 2031
    with pytest.raises(ValueError, match="Listing year"):
        validate_houses(bad)


def test_known_locations_order():
    df = load_houses()
    locations = known_locations(df)
    assert locations[0] == "DHA Defence"
    assert locations[-1] == "Other"
    assert "Gulberg" in locations
    assert "Model Town" in locations
    assert "Johar Town" in locations
    assert "Cantt" in locations
    assert "Wapda Town" in locations
    assert "Askari" in locations


def test_resolve_location_exact_and_case():
    known = ["DHA Defence", "Bahria Town", "Other"]
    assert resolve_location("DHA Defence", known) == ("DHA Defence", True)
    assert resolve_location("dha defence", known) == ("DHA Defence", True)
    assert resolve_location("BAHRIA TOWN", known) == ("Bahria Town", True)


def test_resolve_location_alias():
    known = ["DHA Defence", "Bahria Town", "Other"]
    assert resolve_location("DHA", known) == ("DHA Defence", True)
    assert resolve_location("dha", known) == ("DHA Defence", True)
    assert resolve_location("Bahria", known) == ("Bahria Town", True)


def test_resolve_unknown_location_is_other():
    known = ["DHA Defence", "Bahria Town", "Other"]
    assert resolve_location("Faisal Town", known) == ("Other", False)
    assert resolve_location("Somewhere Else", known) == ("Other", False)


def test_median_price_per_marla_real_data():
    medians = median_price_per_marla(load_houses())
    assert medians["DHA Defence"] == 3_750_000
    assert medians["DHA Defence"] > medians["Johar Town"]
    assert medians["Askari"] > medians["Bahria Town"]
    assert all(value > 0 for value in medians.values())

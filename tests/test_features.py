"""Tests for feature building."""

import pytest

from gharprice.features import (
    DEFAULT_NEAR_AIRPORT,
    DEFAULT_NEAR_BANK,
    DEFAULT_NEAR_SCHOOL,
    DEFAULT_UTILITIES,
    DEFAULT_YEAR_LISTED,
    build_features,
    feature_columns_for,
    validate_inputs,
)


def test_build_features_columns(tiny_df):
    X = build_features(tiny_df)
    assert "area_marla" in X.columns
    assert "utilities" in X.columns
    assert "year_listed" in X.columns
    assert "location_DHA Defence" in X.columns
    assert "location_Bahria Town" in X.columns
    assert "location_Johar Town" in X.columns
    assert len(X) == len(tiny_df)


def test_build_features_one_hot_values(tiny_df):
    X = build_features(tiny_df)
    assert X.loc[0, "location_DHA Defence"] == 1.0
    assert X.loc[0, "location_Bahria Town"] == 0.0
    assert X.loc[2, "location_Bahria Town"] == 1.0
    assert X.loc[4, "location_Johar Town"] == 1.0


def test_build_features_reindex_adds_missing_columns(tiny_df):
    columns = feature_columns_for(tiny_df) + ["location_Other"]
    X = build_features(tiny_df, columns)
    assert list(X.columns) == columns
    assert (X["location_Other"] == 0.0).all()


def test_feature_columns_order(tiny_df):
    columns = feature_columns_for(tiny_df)
    assert columns[:6] == ["area_marla", "utilities", "near_airport",
                           "near_school", "near_bank", "year_listed"]
    location_columns = columns[6:]
    assert location_columns == sorted(location_columns)


def test_defaults_are_the_common_case():
    assert DEFAULT_YEAR_LISTED == 2023
    assert DEFAULT_UTILITIES == 6
    assert DEFAULT_NEAR_AIRPORT == 2
    assert DEFAULT_NEAR_SCHOOL == 0
    assert DEFAULT_NEAR_BANK == 0


def test_validate_inputs_accepts_sane_house():
    validate_inputs(10, 6, 2, 0, 0, 2023)
    validate_inputs(0.5, 0, 0, 0, 0, 2015)
    validate_inputs(40, 6, 5, 5, 5, 2026)


def test_validate_inputs_rejects_zero_area():
    with pytest.raises(ValueError, match="Area must be between"):
        validate_inputs(0, 6, 2, 0, 0, 2023)


def test_validate_inputs_rejects_negative_area():
    with pytest.raises(ValueError, match="Area must be between"):
        validate_inputs(-5, 6, 2, 0, 0, 2023)


def test_validate_inputs_rejects_huge_area():
    with pytest.raises(ValueError, match="Area must be between"):
        validate_inputs(41, 6, 2, 0, 0, 2023)


def test_validate_inputs_rejects_bad_utilities():
    with pytest.raises(ValueError, match="Utilities must be between"):
        validate_inputs(10, 7, 2, 0, 0, 2023)
    with pytest.raises(ValueError, match="Utilities must be between"):
        validate_inputs(10, -1, 2, 0, 0, 2023)


def test_validate_inputs_rejects_bad_facility_counts():
    with pytest.raises(ValueError, match="nearby airports"):
        validate_inputs(10, 6, 6, 0, 0, 2023)
    with pytest.raises(ValueError, match="nearby schools"):
        validate_inputs(10, 6, 2, -1, 0, 2023)


def test_validate_inputs_rejects_bad_year():
    with pytest.raises(ValueError, match="Listing year must be between"):
        validate_inputs(10, 6, 2, 0, 0, 2030)

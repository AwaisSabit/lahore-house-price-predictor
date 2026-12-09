"""Tests for the curated dataset file itself."""

import pandas as pd

from gharprice.data import DATA_PATH, load_houses


def test_dataset_file_is_committed_text():
    text = DATA_PATH.read_text(encoding="utf-8")
    assert text.startswith("location,area_marla,area_sqft,price_pkr,")
    assert len(text) > 100_000


def test_dataset_has_no_missing_values():
    df = load_houses()
    assert not df.isna().any().any()


def test_dataset_area_range():
    df = load_houses()
    assert df["area_marla"].min() >= 2
    assert df["area_marla"].max() <= 40
    assert df["area_marla"].median() == 10.0


def test_dataset_price_range():
    df = load_houses()
    assert df["price_pkr"].min() >= 1_000_000
    assert df["price_pkr"].max() <= 300_000_000
    assert df["price_pkr"].median() == 32_500_000


def test_dataset_price_per_marla_range():
    df = load_houses()
    ppm = df["price_pkr"] / df["area_marla"]
    assert ppm.min() >= 500_000
    assert ppm.max() <= 15_000_000
    assert ppm.median() == 3_250_000


def test_dataset_area_sqft_matches_marla():
    df = load_houses()
    assert (df["area_sqft"] == (df["area_marla"] * 272.25).round(2)).all()


def test_dataset_has_the_named_areas():
    df = load_houses()
    locations = set(df["location"])
    for area in ("DHA Defence", "Bahria Town", "Gulberg", "Model Town",
                 "Johar Town", "Cantt", "Askari", "Wapda Town", "Other"):
        assert area in locations, area
    # Faisal Town and Township are not in the source data.
    assert "Faisal Town" not in locations
    assert "Township" not in locations


def test_dataset_year_range():
    df = load_houses()
    assert df["year_listed"].min() >= 2015
    assert df["year_listed"].max() <= 2026
    assert df["year_listed"].mode().tolist() == [2022]


def test_dataset_utilities_range():
    df = load_houses()
    assert df["utilities"].min() >= 0
    assert df["utilities"].max() <= 6
    assert df["utilities"].median() == 6

"""Regression tests: numbers that must not silently change."""

from gharprice.baselines import fit_baseline
from gharprice.data import load_houses
from gharprice.predict import predict_price


def test_dataset_row_count_is_pinned():
    df = load_houses()
    assert len(df) == 12_781
    assert df["location"].nunique() == 23


def test_dha_median_price_per_marla_is_pinned():
    baseline = fit_baseline(load_houses())
    assert baseline["medians"]["DHA Defence"] == 3_750_000
    assert baseline["medians"]["Bahria Town"] == 3_220_000
    assert baseline["medians"]["Johar Town"] == 3_100_000
    assert baseline["global_median"] == 3_250_000


def test_predict_dha_10_marla_stays_in_range(small_bundle):
    """A 10 marla DHA house must stay in a sane band, whatever the trees do."""
    result = predict_price(small_bundle, 10, "DHA Defence")
    assert 20_000_000 <= result["price"] <= 60_000_000


def test_predict_5_marla_model_town_stays_in_range(small_bundle):
    result = predict_price(small_bundle, 5, "Model Town")
    assert 8_000_000 <= result["price"] <= 40_000_000


def test_predict_1_kanal_dha_stays_in_range(small_bundle):
    result = predict_price(small_bundle, 20, "DHA Defence")
    assert 40_000_000 <= result["price"] <= 120_000_000


def test_area_scales_price_monotonically(small_bundle):
    prices = [predict_price(small_bundle, area, "Bahria Town")["price"]
              for area in (5, 10, 20, 40)]
    assert prices == sorted(prices)

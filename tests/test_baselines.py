"""Tests for the per-location median price baseline."""

from gharprice.baselines import (
    fit_baseline,
    predict_baseline,
    predict_baseline_frame,
)
from gharprice.data import load_houses


def test_fit_baseline_medians(tiny_df):
    baseline = fit_baseline(tiny_df)
    # DHA: 40m/10 marla = 4.0m, 75m/20 marla = 3.75m -> median 3.875m
    assert baseline["medians"]["DHA Defence"] == 3_875_000
    # Bahria: 32m/10 = 3.2m, 16m/5 = 3.2m -> 3.2m
    assert baseline["medians"]["Bahria Town"] == 3_200_000
    assert baseline["medians"]["Johar Town"] == 3_000_000


def test_predict_baseline_uses_location_rate(tiny_df):
    baseline = fit_baseline(tiny_df)
    assert predict_baseline(baseline, 10, "DHA Defence") == 38_750_000
    assert predict_baseline(baseline, 20, "Bahria Town") == 64_000_000


def test_predict_baseline_unknown_location_uses_global(tiny_df):
    baseline = fit_baseline(tiny_df)
    global_rate = baseline["global_median"]
    assert predict_baseline(baseline, 10, "Nowhere") == 10 * global_rate


def test_predict_baseline_frame_length(tiny_df):
    baseline = fit_baseline(tiny_df)
    preds = predict_baseline_frame(baseline, tiny_df)
    assert len(preds) == len(tiny_df)
    assert (preds > 0).all()


def test_baseline_real_data_dha_rate():
    baseline = fit_baseline(load_houses())
    assert baseline["medians"]["DHA Defence"] == 3_750_000
    assert baseline["medians"]["Bahria Town"] == 3_220_000
    assert baseline["global_median"] == 3_250_000


def test_baseline_beats_nothing_but_is_beatable(small_df):
    """Sanity: the baseline is strong but the trees beat it on MAE."""
    from gharprice.evaluate import evaluate_all
    from gharprice.features import build_features, feature_columns_for
    from gharprice.model import train_all

    bundle = train_all(small_df, n_estimators=10)
    metrics = bundle["metrics"]
    assert metrics["baseline"]["mae"] > 0
    assert metrics["random_forest"]["mae"] < metrics["baseline"]["mae"]

"""Tests for evaluation, cross-validation and weakness breakdowns."""

import numpy as np
import pandas as pd
import pytest

from gharprice.evaluate import (
    cross_validate_all,
    evaluate_all,
    feature_importances,
    regression_metrics,
    render_comparison,
    render_importances,
    render_weakness,
    weakness_by_location,
    weakness_by_price_band,
)
from gharprice.model import MODEL_LABELS


def test_regression_metrics_perfect_predictions():
    m = regression_metrics([100, 200, 300], [100, 200, 300])
    assert m["mae"] == 0
    assert m["rmse"] == 0
    assert m["r2"] == 1.0
    assert m["mape"] == 0


def test_regression_metrics_known_values():
    # Errors of 10 and 20 on truths of 100 and 200.
    m = regression_metrics([100, 200], [110, 180])
    assert m["mae"] == 15
    assert m["rmse"] == (250 ** 0.5)
    assert m["mape"] == 10.0


def test_evaluate_all_covers_four_models(small_bundle, small_df):
    bundle = small_bundle
    metrics = bundle["metrics"]
    assert set(metrics) == {"baseline", "linear", "random_forest",
                            "gradient_boosting"}
    for kind, m in metrics.items():
        assert m["mae"] > 0, kind


def test_cross_validate_all_returns_five_scores(small_df):
    from gharprice.features import build_features

    X = build_features(small_df)
    scores = cross_validate_all(X, small_df["price_pkr"], n_estimators=10)
    assert set(scores) == {"linear", "random_forest", "gradient_boosting"}
    for kind, values in scores.items():
        assert len(values) == 5, kind
        assert all(-1 <= s <= 1 for s in values), kind


def test_weakness_by_location_sorted_worst_first():
    frame = pd.DataFrame({"location": ["A", "A", "B", "B", "B", "C"]})
    y_true = [100, 100, 100, 100, 100, 100]
    y_pred = [90, 80, 99, 99, 99, 50]
    table = weakness_by_location(frame, y_true, y_pred, min_rows=1)
    assert list(table.index) == ["C", "A", "B"]
    assert table.loc["C", "mae"] == 50
    assert table.loc["A", "mae"] == 15


def test_weakness_by_location_respects_min_rows():
    frame = pd.DataFrame({"location": ["A", "A", "B"]})
    table = weakness_by_location(frame, [100, 100, 100], [90, 90, 90],
                                 min_rows=3)
    assert table.empty


def test_weakness_by_price_band_covers_bands():
    frame = pd.DataFrame({"price_pkr": [5_000_000, 20_000_000, 40_000_000,
                                        80_000_000, 150_000_000]})
    y_true = frame["price_pkr"].tolist()
    y_pred = [5_500_000, 19_000_000, 44_000_000, 72_000_000, 120_000_000]
    table = weakness_by_price_band(frame, y_true, y_pred)
    assert len(table) == 5
    assert table.loc["under 1 crore", "n"] == 1
    assert table.loc["over 10 crore", "n"] == 1


def test_render_comparison_lists_best_first(small_bundle):
    from gharprice.model import MODEL_LABELS

    text = render_comparison(small_bundle["metrics"], MODEL_LABELS,
                             small_bundle["cv_r2"])
    assert "Random Forest" in text
    assert "Baseline (median/marla)" in text
    assert "Linear Regression" in text
    assert "MAE" in text
    assert "CV R2" in text
    lines = [line for line in text.splitlines() if "Rs " in line]
    best_label = MODEL_LABELS[small_bundle["best"]]
    assert best_label in lines[0]


def test_render_weakness_shows_locations_and_bands():
    loc = pd.DataFrame({"n": [40], "mae": [10_000_000], "mape": [25.0]},
                       index=["Gulberg"])
    band = pd.DataFrame({"n": [10], "mae": [5_000_000], "mape": [30.0]},
                        index=["under 1 crore"])
    text = render_weakness(loc, band)
    assert "Gulberg" in text
    assert "under 1 crore" in text
    assert "Weakest locations" in text


def test_feature_importances_sorted_biggest_first(small_bundle):
    rows = feature_importances(small_bundle["models"]["random_forest"],
                               small_bundle["feature_columns"])
    assert len(rows) == 10
    shares = [share for _, share in rows]
    assert shares == sorted(shares, reverse=True)
    assert all(0 < share <= 1 for share in shares)


def test_feature_importances_sum_to_one(small_bundle):
    rows = feature_importances(small_bundle["models"]["random_forest"],
                               small_bundle["feature_columns"], top_n=None)
    assert sum(share for _, share in rows) == pytest.approx(1.0)


def test_feature_importances_area_dominates(small_bundle):
    rows = feature_importances(small_bundle["models"]["random_forest"],
                               small_bundle["feature_columns"])
    assert rows[0][0] == "area_marla"
    assert rows[0][1] > 0.5


def test_feature_importances_rejects_linear_model(small_bundle):
    with pytest.raises(ValueError, match="does not have feature importances"):
        feature_importances(small_bundle["models"]["linear"],
                            small_bundle["feature_columns"])


def test_render_importances_shows_percentages(small_bundle):
    rows = feature_importances(small_bundle["models"]["random_forest"],
                               small_bundle["feature_columns"])
    text = render_importances(rows)
    assert "What drives the price" in text
    assert "Random Forest" in text
    assert "area_marla" in text
    assert "%" in text

"""Tests for model training and the saved bundle."""

import pytest

from gharprice.model import (
    MODEL_KINDS,
    MODEL_LABELS,
    load_bundle,
    make_model,
    save_bundle,
    train_all,
)


def test_make_model_kinds():
    for kind in ("linear", "random_forest", "gradient_boosting"):
        assert make_model(kind, n_estimators=10) is not None


def test_make_model_unknown_kind():
    with pytest.raises(ValueError, match="Unknown model kind"):
        make_model("neural_net")


def test_model_labels_cover_all_kinds():
    assert set(MODEL_LABELS) == set(MODEL_KINDS)


def test_train_all_returns_full_bundle(small_df):
    bundle = train_all(small_df, n_estimators=10)
    assert set(bundle["models"]) == set(MODEL_KINDS)
    assert bundle["best"] in MODEL_KINDS
    assert bundle["data_rows"] == len(small_df)
    assert bundle["n_train"] + bundle["n_test"] == len(small_df)
    assert bundle["n_test"] == 61  # 20% of 305
    assert len(bundle["feature_columns"]) > 10
    assert "DHA Defence" in bundle["locations"]
    assert "Other" in bundle["locations"]


def test_train_all_metrics_are_sane(small_df):
    bundle = train_all(small_df, n_estimators=10)
    for kind, m in bundle["metrics"].items():
        assert m["mae"] > 0, kind
        assert m["rmse"] >= m["mae"], kind
        assert -1 <= m["r2"] <= 1, kind
        assert m["mape"] > 0, kind
    for kind, scores in bundle["cv_r2"].items():
        assert len(scores) == 5, kind
        assert all(-1 <= s <= 1 for s in scores), kind


def test_train_all_best_is_lowest_mae(small_df):
    bundle = train_all(small_df, n_estimators=10)
    best_mae = bundle["metrics"][bundle["best"]]["mae"]
    assert all(best_mae <= m["mae"] for m in bundle["metrics"].values())


def test_save_and_load_bundle_roundtrip(small_bundle, tmp_path):
    path = tmp_path / "bundle.joblib"
    save_bundle(small_bundle, path)
    assert path.exists()
    loaded = load_bundle(path)
    assert loaded["best"] == small_bundle["best"]
    assert loaded["metrics"] == small_bundle["metrics"]
    assert loaded["feature_columns"] == small_bundle["feature_columns"]
    assert loaded["locations"] == small_bundle["locations"]


def test_load_bundle_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_bundle(tmp_path / "nope.joblib")

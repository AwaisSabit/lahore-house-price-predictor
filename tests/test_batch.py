"""Tests for batch prediction from a CSV file."""

from pathlib import Path

import pandas as pd
import pytest

from gharprice.batch import predict_batch
from gharprice.cli import main

EXAMPLE_PATH = Path(__file__).resolve().parents[1] / "examples" / "batch_input.csv"


def _write_input(tmp_path, rows):
    path = tmp_path / "input.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_predict_batch_writes_predictions(small_bundle, tmp_path):
    input_path = _write_input(tmp_path, [
        {"area_marla": 10, "location": "DHA Defence"},
        {"area_marla": 5, "location": "Model Town"},
    ])
    output_path = tmp_path / "output.csv"
    result = predict_batch(small_bundle, input_path, output_path)
    assert result == {"predicted": 2, "skipped": 0,
                      "output": str(output_path)}
    out = pd.read_csv(output_path)
    assert len(out) == 2
    assert (out["predicted_price_pkr"] > 0).all()
    assert out["predicted_price"].str.startswith("Rs ").all()
    assert list(out["location_used"]) == ["DHA Defence", "Model Town"]
    assert list(out["note"].fillna("")) == ["", ""]


def test_predict_batch_unknown_location_uses_other(small_bundle, tmp_path):
    input_path = _write_input(tmp_path, [
        {"area_marla": 10, "location": "Faisal Town"},
    ])
    output_path = tmp_path / "output.csv"
    result = predict_batch(small_bundle, input_path, output_path)
    assert result["predicted"] == 1
    out = pd.read_csv(output_path)
    assert out.loc[0, "location_used"] == "Other"
    assert "Other-area rate" in out.loc[0, "note"]


def test_predict_batch_skips_invalid_area(small_bundle, tmp_path):
    input_path = _write_input(tmp_path, [
        {"area_marla": 0, "location": "DHA Defence"},
        {"area_marla": 10, "location": "DHA Defence"},
    ])
    output_path = tmp_path / "output.csv"
    result = predict_batch(small_bundle, input_path, output_path)
    assert result == {"predicted": 1, "skipped": 1,
                      "output": str(output_path)}
    out = pd.read_csv(output_path)
    assert len(out) == 1
    assert out.loc[0, "area_marla"] == 10


def test_predict_batch_missing_columns_raises(small_bundle, tmp_path):
    input_path = _write_input(tmp_path, [{"area_marla": 10}])
    with pytest.raises(ValueError, match="must have these columns"):
        predict_batch(small_bundle, input_path, tmp_path / "output.csv")


def test_predict_batch_defaults_missing_optional_columns(
        small_bundle, tmp_path):
    input_path = _write_input(tmp_path, [
        {"area_marla": 10, "location": "DHA Defence"},
    ])
    output_path = tmp_path / "output.csv"
    result = predict_batch(small_bundle, input_path, output_path)
    assert result["predicted"] == 1
    out = pd.read_csv(output_path)
    assert out.loc[0, "predicted_price_pkr"] > 0


def test_cli_predict_batch(small_bundle_path, tmp_path, capsys):
    input_path = _write_input(tmp_path, [
        {"area_marla": 10, "location": "DHA Defence"},
        {"area_marla": 10, "location": "Bahria Town"},
    ])
    output_path = tmp_path / "output.csv"
    code = main(["predict-batch", "--input", str(input_path),
                 "--output", str(output_path),
                 "--model", str(small_bundle_path)])
    assert code == 0
    out = capsys.readouterr().out
    assert "Predicted 2 houses" in out
    assert "skipped 0" in out
    assert str(output_path) in out
    assert pd.read_csv(output_path).shape[0] == 2


def test_example_batch_file_predicts(small_bundle, tmp_path):
    output_path = tmp_path / "output.csv"
    result = predict_batch(small_bundle, EXAMPLE_PATH, output_path)
    assert result["predicted"] == 4
    assert result["skipped"] == 0
    out = pd.read_csv(output_path)
    assert out.loc[3, "location"] == "Faisal Town"
    assert out.loc[3, "location_used"] == "Other"

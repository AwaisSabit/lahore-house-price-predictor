"""Tests for the command line interface."""

import subprocess
import sys

import pytest

from gharprice.cli import main
from tests.conftest import FIXTURE_PATH


def run_cli(argv):
    return main(argv)


def test_cli_train_writes_model_and_report(tmp_path):
    model_path = tmp_path / "model.joblib"
    report_path = tmp_path / "report.md"
    code = run_cli(["train", "--data", str(FIXTURE_PATH),
                    "--model", str(model_path),
                    "--report", str(report_path)])
    assert code == 0
    assert model_path.exists()
    assert report_path.exists()
    assert "Random Forest" in report_path.read_text()


def test_cli_predict_with_trained_bundle(small_bundle_path, capsys):
    code = run_cli(["predict", "--area-marla", "10", "--location", "DHA",
                    "--model", str(small_bundle_path)])
    assert code == 0
    out = capsys.readouterr().out
    assert "Predicted price:" in out
    assert "10 marla in DHA Defence" in out


def test_cli_predict_unknown_location_warns(small_bundle_path, capsys):
    code = run_cli(["predict", "--area-marla", "10",
                    "--location", "Faisal Town",
                    "--model", str(small_bundle_path)])
    assert code == 0
    assert "Other-area rate" in capsys.readouterr().out


def test_cli_predict_bad_area_returns_error(small_bundle_path, capsys):
    code = run_cli(["predict", "--area-marla", "0", "--location", "DHA",
                    "--model", str(small_bundle_path)])
    assert code == 2
    assert "Cannot predict" in capsys.readouterr().out


def test_cli_predict_negative_area_returns_error(small_bundle_path, capsys):
    code = run_cli(["predict", "--area-marla", "-5", "--location", "DHA",
                    "--model", str(small_bundle_path)])
    assert code == 2
    out = capsys.readouterr().out
    assert "Cannot predict" in out
    assert "between 0.5 and 40 marla" in out


def test_cli_predict_area_over_40_returns_error(small_bundle_path, capsys):
    # The training data spans 2-40 marla; bigger plots are refused
    # rather than guessed.
    code = run_cli(["predict", "--area-marla", "41", "--location", "DHA",
                    "--model", str(small_bundle_path)])
    assert code == 2
    out = capsys.readouterr().out
    assert "Cannot predict" in out
    assert "between 0.5 and 40 marla" in out


def test_cli_predict_area_40_is_allowed(small_bundle_path, capsys):
    code = run_cli(["predict", "--area-marla", "40", "--location", "DHA",
                    "--model", str(small_bundle_path)])
    assert code == 0
    assert "Predicted price:" in capsys.readouterr().out


def test_cli_predict_unknown_location_reports_other(small_bundle_path, capsys):
    code = run_cli(["predict", "--area-marla", "10",
                    "--location", "Faisal Town",
                    "--model", str(small_bundle_path)])
    assert code == 0
    out = capsys.readouterr().out
    assert "10 marla in Other" in out
    assert "Other-area rate" in out


def test_cli_predict_missing_model_returns_error(tmp_path, capsys):
    code = run_cli(["predict", "--area-marla", "10", "--location", "DHA",
                    "--model", str(tmp_path / "missing.joblib")])
    assert code == 2
    assert "Run 'gharprice train' first" in capsys.readouterr().out


def test_cli_demo_with_trained_bundle(small_bundle_path, capsys):
    code = run_cli(["demo", "--model", str(small_bundle_path)])
    assert code == 0
    out = capsys.readouterr().out
    assert "1 kanal house in DHA Defence" in out
    assert "Random Forest" in out or "Gradient Boosting" in out


def test_cli_evaluate_prints_table_and_weakness(capsys):
    code = run_cli(["evaluate", "--data", str(FIXTURE_PATH)])
    assert code == 0
    out = capsys.readouterr().out
    assert "held-out houses" in out
    assert "Random Forest" in out
    assert "Weakest locations" in out
    assert "Error by price band" in out


def test_cli_evaluate_shows_feature_importances(capsys):
    code = run_cli(["evaluate", "--data", str(FIXTURE_PATH)])
    assert code == 0
    out = capsys.readouterr().out
    assert "What drives the price" in out
    assert "Random Forest feature importances" in out
    assert "area_marla" in out


def test_cli_demo_trains_when_no_bundle(tmp_path, capsys):
    code = run_cli(["demo", "--data", str(FIXTURE_PATH),
                    "--model", str(tmp_path / "model.joblib")])
    assert code == 0
    out = capsys.readouterr().out
    assert "training one now" in out
    assert "1 kanal house in DHA Defence" in out


def test_cli_entry_point_exists():
    """The installed `gharprice` command runs."""
    result = subprocess.run(
        [sys.executable, "-m", "gharprice.cli", "predict", "--help"],
        capture_output=True, text=True)
    assert result.returncode == 0
    assert "--area-marla" in result.stdout

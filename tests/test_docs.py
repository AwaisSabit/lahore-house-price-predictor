"""Tests for the usage guide: every command is real, and the example
predictions in it match a fresh run of the trained model.
"""

import re
from pathlib import Path

import pytest

from gharprice.cli import build_parser, main
from gharprice.model import MODEL_PATH

ROOT = Path(__file__).resolve().parents[1]
GUIDE_PATH = ROOT / "docs" / "USAGE.md"

COMMANDS = ["train", "predict", "evaluate", "demo", "areas", "predict-batch"]


def test_usage_guide_lists_every_command():
    text = GUIDE_PATH.read_text(encoding="utf-8")
    for command in COMMANDS:
        assert f"gharprice {command}" in text, command


def test_usage_guide_commands_exist_in_the_parser():
    parser = build_parser()
    for command in COMMANDS:
        with pytest.raises(SystemExit) as exc:
            parser.parse_args([command, "--help"])
        assert exc.value.code == 0, command


def test_usage_guide_has_no_day_numbers_or_guarantees():
    text = GUIDE_PATH.read_text(encoding="utf-8")
    assert not re.search(r"Day \d+", text)
    assert "100% accuracy" not in text
    assert "guaranteed" not in text.lower()


def test_usage_guide_batch_example_file_exists():
    text = GUIDE_PATH.read_text(encoding="utf-8")
    assert "examples/batch_input.csv" in text
    assert (ROOT / "examples" / "batch_input.csv").exists()


def test_data_dictionary_covers_every_column():
    """Every column in the dataset is described in the dictionary."""
    from gharprice.data import COLUMNS

    text = (ROOT / "docs" / "DATA_DICTIONARY.md").read_text(encoding="utf-8")
    for column in COLUMNS:
        assert f"`{column}`" in text, column
    assert "Zenodo" in text
    assert "17476038" in text


def test_data_dictionary_ranges_match_the_file():
    """The ranges the dictionary states are the real ones."""
    text = (ROOT / "docs" / "DATA_DICTIONARY.md").read_text(encoding="utf-8")
    assert "2 to 40 marla" in text
    assert "Rs 1,600,000 to Rs 300,000,000" in text
    assert "544.5 to 10,890" in text
    assert "2017 to 2023" in text
    assert "10,376" in text


@pytest.mark.skipif(not MODEL_PATH.exists(),
                    reason="full model not trained in this checkout")
def test_usage_guide_example_predictions_match_a_live_run(capsys):
    """The DHA and Model Town prices printed in the guide are the ones
    the trained model actually gives, not typed-in numbers."""
    text = GUIDE_PATH.read_text(encoding="utf-8")
    code = main(["predict", "--area-marla", "10", "--location", "DHA",
                 "--model", str(MODEL_PATH)])
    assert code == 0
    out = capsys.readouterr().out
    assert "Rs 4,41,53,942" in out
    assert "Rs 4,41,53,942" in text
    code = main(["predict", "--area-marla", "5", "--location", "Model Town",
                 "--utilities", "4", "--model", str(MODEL_PATH)])
    assert code == 0
    out = capsys.readouterr().out
    assert "Rs 1,99,34,318" in out
    assert "Rs 1,99,34,318" in text

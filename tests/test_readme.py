"""Tests for the README: real numbers present, no day numbers, honest."""

import re
from pathlib import Path

README_PATH = Path(__file__).resolve().parents[1] / "README.md"


def test_readme_exists_and_names_the_dataset():
    text = README_PATH.read_text(encoding="utf-8")
    assert "12,781" in text
    assert "Zenodo" in text
    assert "10.5281/zenodo.17476038" in text
    assert "CC-BY-4.0" in text
    assert "Zameen.com" in text


def test_readme_has_the_challenge_line_only():
    text = README_PATH.read_text(encoding="utf-8")
    assert "Built as part of a 30-day portfolio challenge, Nov–Dec 2026." in text
    assert not re.search(r"Day \d+", text)


def test_readme_shows_real_metrics():
    text = README_PATH.read_text(encoding="utf-8")
    assert "8,318,974" in text
    assert "0.834" in text
    assert "19.7%" in text
    assert "Random Forest" in text


def test_readme_has_limitations():
    text = README_PATH.read_text(encoding="utf-8")
    assert "Limitations" in text
    assert "Asking prices, not sale prices" in text
    assert "No bedrooms" in text


def test_readme_has_no_guarantee_language():
    text = README_PATH.read_text(encoding="utf-8").lower()
    assert "100% accuracy" not in text
    assert "no limitations" not in text
    assert "guaranteed" not in text

"""Tests for packaging and project layout."""

from pathlib import Path

import gharprice

ROOT = Path(__file__).resolve().parents[1]


def test_package_version():
    assert gharprice.__version__ == "1.0.0"


def test_pyproject_names_the_package():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'name = "gharprice"' in text
    assert 'version = "1.0.0"' in text
    assert 'gharprice = "gharprice.cli:main"' in text


def test_requirements_match_pyproject():
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert "scikit-learn==1.9.1" in requirements
    assert "pandas==3.1.2" in requirements
    assert "joblib==1.6.0" in requirements


def test_cli_module_imports():
    from gharprice import cli

    assert callable(cli.main)
    assert cli.build_parser() is not None


def test_gitignore_keeps_models_and_venv_out():
    text = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".venv/" in text
    assert "models/*.joblib" in text
    assert "__pycache__/" in text
    assert "data/raw/" in text


def test_licence_is_mit():
    text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "MIT License" in text
    assert "Awais Sabit" in text


def test_data_note_exists():
    text = (ROOT / "data" / "DATA_NOTE.md").read_text(encoding="utf-8")
    assert "CC-BY-4.0" in text
    assert "Type 0" in text
    assert "12,781" in text


def test_changelog_records_version_1_0_0():
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "1.0.0" in text
    assert "12,781" in text
    assert "Random Forest" in text
    assert "predict-batch" in text

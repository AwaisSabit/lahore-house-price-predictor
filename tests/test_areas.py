"""Tests for the areas command: what each area costs per marla."""

from gharprice.areas import area_table, render_areas
from gharprice.cli import main
from tests.conftest import FIXTURE_PATH


def test_area_table_sorted_most_expensive_first(tiny_df):
    rows = area_table(tiny_df)
    assert [row["location"] for row in rows] == [
        "DHA Defence", "Bahria Town", "Johar Town"]
    prices = [row["median_per_marla"] for row in rows]
    assert prices == sorted(prices, reverse=True)


def test_area_table_counts_houses_and_medians(tiny_df):
    rows = {row["location"]: row for row in area_table(tiny_df)}
    assert rows["DHA Defence"]["houses"] == 2
    assert rows["DHA Defence"]["median_per_marla"] == 3_875_000
    assert rows["Bahria Town"]["houses"] == 2
    assert rows["Bahria Town"]["median_per_marla"] == 3_200_000
    assert rows["Johar Town"]["houses"] == 1
    assert rows["Johar Town"]["median_per_marla"] == 3_000_000


def test_render_areas_shows_prices(tiny_df):
    text = render_areas(area_table(tiny_df))
    assert "Median asking price per marla" in text
    assert "DHA Defence" in text
    assert "Rs 38.75 lakh" in text
    assert "Johar Town" in text
    assert "Rs 30 lakh" in text


def test_cli_areas_lists_every_location(small_df, capsys):
    code = main(["areas", "--data", str(FIXTURE_PATH)])
    assert code == 0
    out = capsys.readouterr().out
    assert "Median asking price per marla" in out
    for location in small_df["location"].unique():
        assert location in out, location
    assert "Askari" in out

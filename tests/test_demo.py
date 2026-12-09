"""Tests for the demo."""

from gharprice.demo import EXAMPLE_HOUSES, build_demo, render_demo


def test_example_houses_cover_five_areas():
    assert len(EXAMPLE_HOUSES) == 5
    locations = [loc for _, loc, _ in EXAMPLE_HOUSES]
    assert "DHA Defence" in locations
    assert "Bahria Town" in locations
    assert "Gulberg" in locations
    assert "Model Town" in locations
    assert "Johar Town" in locations


def test_build_demo_returns_five_predictions(small_bundle):
    rows = build_demo(small_bundle)
    assert len(rows) == 5
    for description, location, area, result in rows:
        assert result["price"] > 0
        assert result["location"] == location
        assert result["area_marla"] == area


def test_render_demo_shows_examples_and_table(small_bundle):
    text = render_demo(small_bundle, build_demo(small_bundle))
    assert "demo" in text.lower()
    assert "1 kanal house in DHA Defence" in text
    assert "10 marla house in Bahria Town" in text
    assert "Random Forest" in text
    assert "asking prices" in text

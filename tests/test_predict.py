"""Tests for single-house prediction."""

import pytest

from gharprice.predict import predict_price, render_prediction


def test_predict_price_positive_and_consistent(small_bundle):
    result = predict_price(small_bundle, 10, "DHA Defence")
    assert result["price"] > 0
    assert result["price_per_marla"] == pytest.approx(result["price"] / 10)
    assert result["location"] == "DHA Defence"
    assert result["location_matched"] is True
    assert result["model"] == small_bundle["best"]
    assert result["test_mae"] > 0


def test_predict_price_deterministic(small_bundle):
    first = predict_price(small_bundle, 10, "DHA Defence")
    second = predict_price(small_bundle, 10, "DHA Defence")
    assert first["price"] == second["price"]


def test_predict_price_bigger_house_costs_more(small_bundle):
    small = predict_price(small_bundle, 5, "DHA Defence")
    big = predict_price(small_bundle, 20, "DHA Defence")
    assert big["price"] > small["price"]


def test_predict_price_dha_costs_more_than_johar(small_bundle):
    dha = predict_price(small_bundle, 10, "DHA Defence")
    johar = predict_price(small_bundle, 10, "Johar Town")
    assert dha["price"] > johar["price"]


def test_predict_price_alias_dha(small_bundle):
    result = predict_price(small_bundle, 10, "DHA")
    assert result["location"] == "DHA Defence"
    assert result["location_matched"] is True


def test_predict_price_unknown_location_falls_back(small_bundle):
    result = predict_price(small_bundle, 10, "Faisal Town")
    assert result["location"] == "Other"
    assert result["location_matched"] is False


def test_predict_price_rejects_bad_area(small_bundle):
    with pytest.raises(ValueError, match="Area must be between"):
        predict_price(small_bundle, 0, "DHA Defence")
    with pytest.raises(ValueError, match="Area must be between"):
        predict_price(small_bundle, 500, "DHA Defence")


def test_render_prediction_shows_price_and_inputs(small_bundle):
    result = predict_price(small_bundle, 10, "DHA Defence")
    text = render_prediction(result)
    assert "Predicted price:" in text
    assert "Price per marla:" in text
    assert "10 marla in DHA Defence" in text
    assert "not a guarantee" in text


def test_render_prediction_warns_on_unknown_location(small_bundle):
    result = predict_price(small_bundle, 10, "Faisal Town")
    text = render_prediction(result)
    assert "Other-area rate" in text

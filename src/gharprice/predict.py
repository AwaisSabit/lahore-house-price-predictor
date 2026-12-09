"""Predict one house price with the trained bundle, with a breakdown."""

import pandas as pd

from .data import resolve_location
from .features import (
    DEFAULT_NEAR_AIRPORT,
    DEFAULT_NEAR_BANK,
    DEFAULT_NEAR_SCHOOL,
    DEFAULT_UTILITIES,
    DEFAULT_YEAR_LISTED,
    build_features,
    validate_inputs,
)
from .formatting import format_pkr, format_price_per_marla


def predict_price(bundle: dict, area_marla: float, location: str,
                  year_listed: int = DEFAULT_YEAR_LISTED,
                  utilities: int = DEFAULT_UTILITIES,
                  near_airport: int = DEFAULT_NEAR_AIRPORT,
                  near_school: int = DEFAULT_NEAR_SCHOOL,
                  near_bank: int = DEFAULT_NEAR_BANK) -> dict:
    """Predict a price for one house description.

    Returns the prediction plus the inputs as understood, so the caller
    can show exactly what went into it. An unknown location falls back
    to "Other" and says so.
    """
    validate_inputs(area_marla, utilities, near_airport, near_school,
                    near_bank, year_listed)
    canonical, matched = resolve_location(
        location, bundle.get("locations", []))
    row = pd.DataFrame([{
        "area_marla": float(area_marla),
        "location": canonical,
        "utilities": int(utilities),
        "near_airport": int(near_airport),
        "near_school": int(near_school),
        "near_bank": int(near_bank),
        "year_listed": int(year_listed),
    }])
    X = build_features(row, bundle["feature_columns"])
    model = bundle["models"][bundle["best"]]
    price = float(model.predict(X)[0])
    return {
        "price": price,
        "price_per_marla": price / area_marla,
        "model": bundle["best"],
        "test_mae": bundle["metrics"][bundle["best"]]["mae"],
        "location": canonical,
        "location_matched": matched,
        "area_marla": float(area_marla),
        "year_listed": int(year_listed),
        "utilities": int(utilities),
        "near_airport": int(near_airport),
        "near_school": int(near_school),
        "near_bank": int(near_bank),
    }


def render_prediction(result: dict) -> str:
    """A readable breakdown of one prediction."""
    lines = [
        f"Predicted price: {format_pkr(result['price'])}",
        f"Price per marla: {format_price_per_marla(result['price_per_marla'])}",
        "",
        f"House: {result['area_marla']:g} marla in {result['location']}, "
        f"listed {result['year_listed']}",
        f"Utilities connected: {result['utilities']} of 6; nearby: "
        f"{result['near_airport']} airport, {result['near_school']} school, "
        f"{result['near_bank']} bank",
        f"Model: {result['model'].replace('_', ' ').title()} "
        f"(held-out MAE {format_pkr(result['test_mae'])})",
        f"So the true asking price is typically within about "
        f"{format_pkr(result['test_mae'])} of this figure — not a guarantee.",
    ]
    if not result["location_matched"]:
        lines.append(
            "Note: that location is not one of the named areas in the data, "
            "so the prediction uses the Other-area rate.")
    return "\n".join(lines)

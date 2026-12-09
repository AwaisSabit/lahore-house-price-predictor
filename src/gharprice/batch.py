"""Predict prices for many houses at once, from a CSV file.

The input file needs `area_marla` and `location` columns. The other
prediction inputs are optional and fall back to the usual defaults
when a column is missing. Rows that fail validation are skipped and
counted, never silently invented.
"""

import pandas as pd

from .features import (
    DEFAULT_NEAR_AIRPORT,
    DEFAULT_NEAR_BANK,
    DEFAULT_NEAR_SCHOOL,
    DEFAULT_UTILITIES,
    DEFAULT_YEAR_LISTED,
)
from .formatting import format_lakh_crore
from .predict import predict_price

REQUIRED_COLUMNS = ["area_marla", "location"]

OPTIONAL_DEFAULTS = {
    "year_listed": DEFAULT_YEAR_LISTED,
    "utilities": DEFAULT_UTILITIES,
    "near_airport": DEFAULT_NEAR_AIRPORT,
    "near_school": DEFAULT_NEAR_SCHOOL,
    "near_bank": DEFAULT_NEAR_BANK,
}


def predict_batch(bundle: dict, input_path, output_path) -> dict:
    """Predict every house in a CSV and write the predictions out.

    Returns how many houses were predicted and how many rows were
    skipped. The output keeps the input columns and adds
    `predicted_price_pkr`, `predicted_price`, `location_used` and
    `note`.
    """
    frame = pd.read_csv(input_path)
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(
            "The input file must have these columns: "
            + ", ".join(missing))
    for column, default in OPTIONAL_DEFAULTS.items():
        if column not in frame.columns:
            frame[column] = default
        frame[column] = frame[column].fillna(default)

    rows = []
    skipped = 0
    for _, house in frame.iterrows():
        try:
            result = predict_price(
                bundle, float(house["area_marla"]), str(house["location"]),
                year_listed=int(house["year_listed"]),
                utilities=int(house["utilities"]),
                near_airport=int(house["near_airport"]),
                near_school=int(house["near_school"]),
                near_bank=int(house["near_bank"]))
        except ValueError:
            skipped += 1
            continue
        row = house.to_dict()
        row["predicted_price_pkr"] = result["price"]
        row["predicted_price"] = format_lakh_crore(result["price"])
        row["location_used"] = result["location"]
        row["note"] = "" if result["location_matched"] else (
            "Location not in the data, used the Other-area rate.")
        rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(output_path, index=False)
    return {"predicted": len(rows), "skipped": skipped,
            "output": str(output_path)}

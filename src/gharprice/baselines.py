"""Baseline: each location's median asking price per marla.

The baseline predicts price as area times the location's median price
per marla. It is deliberately simple and surprisingly strong — most of
a Lahore house's price is its size times its area's going rate — so the
fancier models have to beat it to earn their place.
"""

import pandas as pd


def fit_baseline(df: pd.DataFrame) -> dict:
    """Median price per marla per location, plus a global fallback."""
    per_marla = df["price_pkr"] / df["area_marla"]
    medians = per_marla.groupby(df["location"]).median().to_dict()
    return {
        "medians": {str(k): float(v) for k, v in medians.items()},
        "global_median": float(per_marla.median()),
    }


def predict_baseline(baseline: dict, area_marla: float, location: str) -> float:
    """One baseline prediction: area times the location's median rate."""
    rate = baseline["medians"].get(location, baseline["global_median"])
    return float(area_marla * rate)


def predict_baseline_frame(baseline: dict, df: pd.DataFrame) -> pd.Series:
    """Baseline predictions for every row of a frame."""
    rates = df["location"].map(baseline["medians"]).fillna(baseline["global_median"])
    return (df["area_marla"] * rates).astype(float)

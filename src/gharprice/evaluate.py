"""Held-out evaluation, cross-validation, and where the model is weakest.

All money metrics are in PKR on the held-out test set, so the numbers
mean what they say: MAE is the average rupee error on houses the model
never saw in training.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score

from .baselines import predict_baseline_frame
from .formatting import format_lakh_crore, format_pkr

CV_FOLDS = 5
CV_RANDOM_STATE = 42
MIN_ROWS_FOR_LOCATION_WEAKNESS = 30

PRICE_BANDS = [0, 10_000_000, 25_000_000, 50_000_000, 100_000_000, 300_000_000]
PRICE_BAND_LABELS = ["under 1 crore", "1-2.5 crore", "2.5-5 crore",
                     "5-10 crore", "over 10 crore"]


def regression_metrics(y_true, y_pred) -> dict:
    """MAE, RMSE, R2 and MAPE for one set of predictions."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "r2": float(r2_score(y_true, y_pred)),
        "mape": float(np.mean(np.abs(y_true - y_pred) / y_true) * 100),
    }


def predict_with(models: dict, kind: str, X) -> np.ndarray:
    """Predict with one model kind from a trained bundle's models."""
    if kind == "baseline":
        raise ValueError("Baseline predictions need the raw frame, not X. "
                         "Use predict_baseline_frame instead.")
    return np.asarray(models[kind].predict(X), dtype=float)


def evaluate_all(models: dict, X_train, X_test, y_train, y_test,
                 test_frame: pd.DataFrame) -> dict:
    """Held-out metrics for every model kind."""
    results = {}
    for kind in ("linear", "random_forest", "gradient_boosting"):
        results[kind] = regression_metrics(y_test, models[kind].predict(X_test))
    results["baseline"] = regression_metrics(
        y_test, predict_baseline_frame(models["baseline"], test_frame))
    return results


def cross_validate_all(X, y, n_estimators: int = 300) -> dict:
    """Shuffled 5-fold cross-validated R2 for the three learned models.

    Shuffling matters: the data file is ordered by location, so an
    unshuffled split would hand each fold a different set of societies
    and the scores would be meaningless.
    """
    from .model import make_model

    cv = KFold(CV_FOLDS, shuffle=True, random_state=CV_RANDOM_STATE)
    scores = {}
    for kind in ("linear", "random_forest", "gradient_boosting"):
        model = make_model(kind, n_estimators=n_estimators)
        scores[kind] = [float(s) for s in cross_val_score(
            model, X, y, cv=cv, scoring="r2")]
    return scores


def weakness_by_location(test_frame: pd.DataFrame, y_true, y_pred,
                         min_rows: int = MIN_ROWS_FOR_LOCATION_WEAKNESS) -> pd.DataFrame:
    """Per-location error for the best model, worst first."""
    frame = test_frame[["location"]].copy()
    frame["abs_error"] = np.abs(np.asarray(y_true) - np.asarray(y_pred))
    frame["pct_error"] = frame["abs_error"] / np.asarray(y_true) * 100
    grouped = frame.groupby("location").agg(
        n=("abs_error", "size"), mae=("abs_error", "mean"),
        mape=("pct_error", "mean"))
    return grouped[grouped["n"] >= min_rows].sort_values("mae", ascending=False)


def weakness_by_price_band(test_frame: pd.DataFrame, y_true, y_pred) -> pd.DataFrame:
    """Per-price-band error for the best model, cheapest band first."""
    frame = pd.DataFrame({"price": np.asarray(y_true, dtype=float)})
    frame["abs_error"] = np.abs(np.asarray(y_true) - np.asarray(y_pred))
    frame["pct_error"] = frame["abs_error"] / frame["price"] * 100
    frame["band"] = pd.cut(frame["price"], PRICE_BANDS, labels=PRICE_BAND_LABELS)
    return frame.groupby("band", observed=True).agg(
        n=("abs_error", "size"), mae=("abs_error", "mean"),
        mape=("pct_error", "mean"))


def feature_importances(model, feature_columns, top_n: int = 10) -> list:
    """(feature, share) pairs for a tree model, biggest first.

    The share is the fraction of the model's splits each feature
    accounts for, so the shares add up to 1 across all features.
    Models without tree splits, like Linear Regression, raise a plain
    error instead of inventing a number.
    """
    if not hasattr(model, "feature_importances_"):
        raise ValueError("This model does not have feature importances.")
    pairs = sorted(zip(feature_columns, model.feature_importances_),
                   key=lambda pair: pair[1], reverse=True)
    rows = [(name, float(share)) for name, share in pairs]
    return rows if top_n is None else rows[:top_n]


def render_importances(rows: list, label: str = "Random Forest") -> str:
    """The feature importances, biggest first, as percentages."""
    lines = [f"What drives the price ({label} feature importances):"]
    for name, share in rows:
        display = name.replace("location_", "")
        lines.append(f"  {display:<28s} {share * 100:5.1f}%")
    return "\n".join(lines)


def render_comparison(metrics: dict, labels: dict, cv_r2: dict = None) -> str:
    """The held-out comparison table, plain text."""
    lines = ["Model                    MAE            RMSE          R2    MAPE"]
    lines.append("-" * 70)
    order = sorted(metrics, key=lambda kind: metrics[kind]["mae"])
    for kind in order:
        m = metrics[kind]
        cv = ""
        if cv_r2 and kind in cv_r2:
            scores = cv_r2[kind]
            cv = f"  CV R2 {np.mean(scores):.3f}"
        lines.append(
            f"{labels[kind]:<24s} {format_lakh_crore(m['mae']):<14s} "
            f"{format_lakh_crore(m['rmse']):<14s} {m['r2']:5.3f}  {m['mape']:4.1f}%{cv}")
    return "\n".join(lines)


def render_weakness(location_table: pd.DataFrame,
                    band_table: pd.DataFrame) -> str:
    """The weakest spots, worst first, plain text."""
    lines = ["Weakest locations (average error, worst first):"]
    for loc, row in location_table.iterrows():
        lines.append(f"  {loc:<28s} {format_pkr(row['mae']):<28s} "
                     f"MAPE {row['mape']:.1f}%  (n={int(row['n'])})")
    lines.append("")
    lines.append("Error by price band:")
    for band, row in band_table.iterrows():
        lines.append(f"  {band:<15s} {format_pkr(row['mae']):<28s} "
                     f"MAPE {row['mape']:.1f}%  (n={int(row['n'])})")
    return "\n".join(lines)

"""Train all four models, pick the best by held-out MAE, save the bundle.

Models: the per-location median baseline, Linear Regression, Random
Forest and Gradient Boosting. The bundle is a joblib file holding the
best model plus everything needed to predict again: feature columns,
location medians, metrics and the data size it was trained on. Model
files stay local-only (see .gitignore) and are regenerable with
`gharprice train`.
"""

from pathlib import Path

import joblib
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from .baselines import fit_baseline
from .data import known_locations
from .evaluate import cross_validate_all, evaluate_all
from .features import build_features, feature_columns_for

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "gharprice.joblib"

MODEL_KINDS = ["baseline", "linear", "random_forest", "gradient_boosting"]
MODEL_LABELS = {
    "baseline": "Baseline (median/marla)",
    "linear": "Linear Regression",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
}

TEST_SIZE = 0.2
RANDOM_STATE = 42
N_ESTIMATORS = 300


def make_model(kind: str, n_estimators: int = N_ESTIMATORS):
    """Build one untrained model by kind."""
    if kind == "linear":
        return LinearRegression()
    if kind == "random_forest":
        return RandomForestRegressor(n_estimators=n_estimators,
                                     random_state=RANDOM_STATE, n_jobs=-1)
    if kind == "gradient_boosting":
        return GradientBoostingRegressor(random_state=RANDOM_STATE)
    raise ValueError(f"Unknown model kind: {kind}")


def train_all(df, test_size: float = TEST_SIZE,
              random_state: int = RANDOM_STATE,
              n_estimators: int = N_ESTIMATORS) -> dict:
    """Train every model on an 80/20 split and return the full bundle."""
    feature_columns = feature_columns_for(df)
    X = build_features(df, feature_columns)
    y = df["price_pkr"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state)

    baseline = fit_baseline(df.loc[X_train.index])
    models = {"baseline": baseline}
    for kind in ("linear", "random_forest", "gradient_boosting"):
        model = make_model(kind, n_estimators=n_estimators)
        model.fit(X_train, y_train)
        models[kind] = model

    metrics = evaluate_all(models, X_train, X_test, y_train, y_test,
                           df.loc[X_test.index])
    cv_scores = cross_validate_all(X, y, n_estimators=n_estimators)
    best = min(metrics, key=lambda kind: metrics[kind]["mae"])
    return {
        "models": models,
        "best": best,
        "feature_columns": feature_columns,
        "locations": known_locations(df),
        "metrics": metrics,
        "cv_r2": cv_scores,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "data_rows": int(len(df)),
        "test_size": test_size,
        "random_state": random_state,
    }


def save_bundle(bundle: dict, path: Path = MODEL_PATH) -> Path:
    """Save a trained bundle to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


def load_bundle(path: Path = MODEL_PATH) -> dict:
    """Load a trained bundle; raises FileNotFoundError when absent."""
    return joblib.load(path)

"""Command line interface for the Lahore house price predictor.

Commands: train, predict, evaluate, demo, areas, predict-batch.
"""

import argparse
from pathlib import Path

from sklearn.model_selection import train_test_split

from .areas import area_table, render_areas
from .baselines import predict_baseline_frame
from .batch import predict_batch
from .data import DATA_PATH, load_houses, validate_houses
from .demo import build_demo, render_demo
from .evaluate import (
    feature_importances,
    render_comparison,
    render_importances,
    render_weakness,
    weakness_by_location,
    weakness_by_price_band,
)
from .features import (
    DEFAULT_NEAR_AIRPORT,
    DEFAULT_NEAR_BANK,
    DEFAULT_NEAR_SCHOOL,
    DEFAULT_UTILITIES,
    DEFAULT_YEAR_LISTED,
    build_features,
)
from .model import MODEL_LABELS, MODEL_PATH, load_bundle, save_bundle, train_all
from .predict import predict_price, render_prediction

REPORT_PATH = Path(__file__).resolve().parents[2] / "reports" / "model-comparison.md"


def _load_data(path):
    df = load_houses(path)
    validate_houses(df)
    return df


def _load_bundle(path):
    """Load a trained bundle, or None with a hint if it is missing."""
    try:
        return load_bundle(path)
    except FileNotFoundError:
        print(f"No trained model found at {path}.")
        print("Run 'gharprice train' first.")
        return None


def _train_and_save(args):
    df = _load_data(args.data)
    print(f"Training on {len(df):,} houses...")
    bundle = train_all(df)
    save_bundle(bundle, args.model)
    print(f"Best model: {MODEL_LABELS[bundle['best']]} "
          f"(held-out MAE "
          f"{bundle['metrics'][bundle['best']]['mae']:,.0f} PKR).")
    return df, bundle


def cmd_train(args) -> int:
    df, bundle = _train_and_save(args)
    print(render_comparison(bundle["metrics"], MODEL_LABELS, bundle["cv_r2"]))
    write_comparison_report(bundle, args.report)
    print(f"Comparison report written to {args.report}.")
    print(f"Model saved to {args.model}.")
    return 0


def cmd_predict(args) -> int:
    bundle = _load_bundle(args.model)
    if bundle is None:
        return 2
    try:
        result = predict_price(
            bundle, args.area_marla, args.location,
            year_listed=args.year, utilities=args.utilities,
            near_airport=args.near_airport, near_school=args.near_school,
            near_bank=args.near_bank)
    except ValueError as exc:
        print(f"Cannot predict: {exc}")
        return 2
    print(render_prediction(result))
    return 0


def cmd_evaluate(args) -> int:
    df = _load_data(args.data)
    bundle = train_all(df)
    print(f"Evaluated on {bundle['n_test']:,} held-out houses "
          f"(trained on {bundle['n_train']:,}).")
    print(render_comparison(bundle["metrics"], MODEL_LABELS, bundle["cv_r2"]))
    print()
    print("Where the best model is weakest:")
    X = build_features(df, bundle["feature_columns"])
    _, X_test, _, y_test = train_test_split(
        X, df["price_pkr"], test_size=bundle["test_size"],
        random_state=bundle["random_state"])
    test_frame = df.loc[X_test.index]
    best_model = bundle["models"][bundle["best"]]
    if bundle["best"] == "baseline":
        y_pred = predict_baseline_frame(best_model, test_frame)
    else:
        y_pred = best_model.predict(X_test)
    print(render_weakness(
        weakness_by_location(test_frame, y_test, y_pred),
        weakness_by_price_band(test_frame, y_test, y_pred)))
    print()
    print(render_importances(
        feature_importances(bundle["models"]["random_forest"],
                            bundle["feature_columns"])))
    return 0


def cmd_demo(args) -> int:
    bundle = _load_bundle(args.model)
    if bundle is None:
        print("No trained model found, training one now...")
        _df, bundle = _train_and_save(args)
    print(render_demo(bundle, build_demo(bundle)))
    return 0


def cmd_areas(args) -> int:
    df = _load_data(args.data)
    print(render_areas(area_table(df)))
    return 0


def cmd_predict_batch(args) -> int:
    bundle = _load_bundle(args.model)
    if bundle is None:
        return 2
    try:
        result = predict_batch(bundle, args.input, args.output)
    except ValueError as exc:
        print(f"Cannot predict: {exc}")
        return 2
    print(f"Predicted {result['predicted']} houses, "
          f"skipped {result['skipped']} rows.")
    print(f"Predictions written to {result['output']}.")
    return 0


def write_comparison_report(bundle: dict, path: Path) -> Path:
    """Write the held-out comparison table to a Markdown report."""
    lines = ["# Model comparison — Lahore house prices", ""]
    lines.append(f"Trained on {bundle['data_rows']:,} real listings "
                 f"({bundle['n_train']:,} train, {bundle['n_test']:,} test).")
    lines.append("")
    lines.append("Held-out results (houses the models never saw), in PKR:")
    lines.append("")
    lines.append("| Model | MAE | RMSE | R2 | MAPE | CV R2 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    order = sorted(bundle["metrics"],
                   key=lambda kind: bundle["metrics"][kind]["mae"])
    for kind in order:
        m = bundle["metrics"][kind]
        cv = bundle["cv_r2"].get(kind)
        cv_text = f"{sum(cv) / len(cv):.3f}" if cv else "—"
        lines.append(
            f"| {MODEL_LABELS[kind]} | {m['mae']:,.0f} | {m['rmse']:,.0f} | "
            f"{m['r2']:.3f} | {m['mape']:.1f}% | {cv_text} |")
    lines.append("")
    lines.append("Best model: "
                 f"{MODEL_LABELS[bundle['best']]} (lowest held-out MAE).")
    lines.append("")
    lines.append("These are asking prices from Zameen.com listings, not "
                 "sale prices. See the README Limitations section.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gharprice",
        description="Predict house prices in Lahore from real listings.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train all models and save the best.")
    p_train.add_argument("--data", type=Path, default=DATA_PATH)
    p_train.add_argument("--model", type=Path, default=MODEL_PATH)
    p_train.add_argument("--report", type=Path, default=REPORT_PATH)
    p_train.set_defaults(func=cmd_train)

    p_predict = sub.add_parser("predict", help="Predict one house price.")
    p_predict.add_argument("--area-marla", type=float, required=True,
                           help="Plot size in marla, e.g. 10.")
    p_predict.add_argument("--location", required=True,
                           help="Area, e.g. DHA, Bahria Town, Gulberg.")
    p_predict.add_argument("--year", type=int, default=DEFAULT_YEAR_LISTED,
                           help="Listing year (default 2023).")
    p_predict.add_argument("--utilities", type=int, default=DEFAULT_UTILITIES,
                           help="Utilities connected, 0-6 (default 6).")
    p_predict.add_argument("--near-airport", type=int,
                           default=DEFAULT_NEAR_AIRPORT,
                           help="Nearby airports, 0-5 (default 2).")
    p_predict.add_argument("--near-school", type=int,
                           default=DEFAULT_NEAR_SCHOOL,
                           help="Nearby schools, 0-5 (default 0).")
    p_predict.add_argument("--near-bank", type=int, default=DEFAULT_NEAR_BANK,
                           help="Nearby banks, 0-5 (default 0).")
    p_predict.add_argument("--model", type=Path, default=MODEL_PATH)
    p_predict.set_defaults(func=cmd_predict)

    p_eval = sub.add_parser("evaluate", help="Print the held-out comparison.")
    p_eval.add_argument("--data", type=Path, default=DATA_PATH)
    p_eval.set_defaults(func=cmd_evaluate)

    p_demo = sub.add_parser("demo", help="Predict prices for example houses.")
    p_demo.add_argument("--data", type=Path, default=DATA_PATH)
    p_demo.add_argument("--model", type=Path, default=MODEL_PATH)
    p_demo.set_defaults(func=cmd_demo)

    p_areas = sub.add_parser(
        "areas", help="List every area with its median price per marla.")
    p_areas.add_argument("--data", type=Path, default=DATA_PATH)
    p_areas.set_defaults(func=cmd_areas)

    p_batch = sub.add_parser(
        "predict-batch", help="Predict prices for houses in a CSV file.")
    p_batch.add_argument("--input", type=Path, required=True,
                         help="CSV with area_marla and location columns.")
    p_batch.add_argument("--output", type=Path, required=True,
                         help="Where to write the predictions CSV.")
    p_batch.add_argument("--model", type=Path, default=MODEL_PATH)
    p_batch.set_defaults(func=cmd_predict_batch)

    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

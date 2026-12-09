"""Demo: predict prices for five typical Lahore houses and show how the
models compare on them.
"""

from .evaluate import render_comparison
from .formatting import format_lakh_crore
from .model import MODEL_LABELS
from .predict import predict_price

# (description, location, area in marla)
EXAMPLE_HOUSES = [
    ("1 kanal house in DHA Defence", "DHA Defence", 20),
    ("10 marla house in Bahria Town", "Bahria Town", 10),
    ("10 marla house in Gulberg", "Gulberg", 10),
    ("5 marla house in Model Town", "Model Town", 5),
    ("7 marla house in Johar Town", "Johar Town", 7),
]


def build_demo(bundle: dict) -> list:
    """Predict each example house with the best model."""
    rows = []
    for description, location, area in EXAMPLE_HOUSES:
        result = predict_price(bundle, area, location)
        rows.append((description, location, area, result))
    return rows


def render_demo(bundle: dict, rows: list) -> str:
    """The demo output: comparison table, then the example houses."""
    lines = [
        "Lahore house price predictor — demo",
        f"Trained on {bundle['data_rows']:,} real listings "
        f"({bundle['n_train']:,} train, {bundle['n_test']:,} test).",
        "",
        "Held-out results (houses the models never saw):",
        render_comparison(bundle["metrics"], MODEL_LABELS, bundle["cv_r2"]),
        "",
        "Example houses (best model — "
        f"{MODEL_LABELS[bundle['best']]}):",
    ]
    for description, location, area, result in rows:
        lines.append(
            f"  {description:<32s} {format_lakh_crore(result['price']):<16s} "
            f"({format_lakh_crore(result['price_per_marla'])} per marla)")
    lines.append("")
    lines.append("Prices are asking prices from Zameen.com listings, in PKR.")
    return "\n".join(lines)

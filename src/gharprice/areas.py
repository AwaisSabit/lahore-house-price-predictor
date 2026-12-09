"""List every area with its median asking price per marla.

A quick look at what each area costs, before predicting a house there.
"""

from .data import median_price_per_marla
from .formatting import format_lakh_crore


def area_table(df) -> list:
    """One row per location: houses and median price per marla.

    Sorted by median price per marla, most expensive first, so the
    priciest areas are at the top.
    """
    medians = median_price_per_marla(df)
    counts = df["location"].value_counts().to_dict()
    rows = [
        {"location": loc, "houses": counts[loc],
         "median_per_marla": medians[loc]}
        for loc in medians
    ]
    return sorted(rows, key=lambda row: row["median_per_marla"],
                  reverse=True)


def render_areas(rows: list) -> str:
    """The areas table, plain text."""
    lines = ["Median asking price per marla by area (most expensive first):",
             ""]
    lines.append(f"{'Area':<20s} {'Houses':>7s}  {'Median per marla':>16s}")
    lines.append("-" * 47)
    for row in rows:
        lines.append(
            f"{row['location']:<20s} {row['houses']:>7d}  "
            f"{format_lakh_crore(row['median_per_marla']):>16s}")
    return "\n".join(lines)

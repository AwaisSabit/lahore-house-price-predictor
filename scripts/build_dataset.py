"""Build the clean Lahore houses file from the public Zenodo download.

Source: "Exploring Data-driven Real Estate Price Prediction in a Developing
Country: The Case of Pakistan", Touseef Tahir, Zenodo record 17476038,
DOI 10.5281/zenodo.17476038, licence CC-BY-4.0. The file holds 50,523
Zameen.com listings for Lahore, collected 2020-2024.

Download the file "50-Thousands-Properties- dataset.xlsx" from
https://zenodo.org/records/17476038 and put it in data/raw/ (that folder
is git-ignored: the raw file is 5 MB of binary data), then run:

    python scripts/build_dataset.py

The script writes data/lahore_houses.csv, the clean, committed dataset.
It needs openpyxl installed to read the .xlsx file; that is a curation-time
dependency only, the package itself reads the CSV.

Cleaning steps, in order:
1. Keep Type 0 rows only. The source codes property type as 0, 1 and 2
   without publishing the key. Type 0 is taken as houses: its median
   price per marla (Rs 33.5 lakh) is far above Type 1 (Rs 11.8 lakh),
   which fits built houses carrying construction value on top of land,
   while Type 1 fits empty plots. This is an inference, stated as one
   in data/DATA_NOTE.md, not a documented fact.
2. Keep plot sizes from 2 to 40 marla (standard Lahore house plots).
3. Keep prices from Rs 10 lakh to Rs 30 crore.
4. Keep price per marla from Rs 5 lakh to Rs 1.5 crore.
5. Drop repeated listings: rows sharing society, area, price and
   coordinates are the same property scraped again. Coordinates in the
   source are block-level, so this keeps genuinely different houses
   that happen to share a society, size and price.
6. Shorten society names ("DHA Defence, Lahore, Punjab" -> "DHA
   Defence") and group societies with fewer than 100 rows into "Other".
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

SOURCE_URL = "https://zenodo.org/records/17476038"
SOURCE_DOI = "10.5281/zenodo.17476038"
SOURCE_LICENCE = "CC-BY-4.0"
SOURCE_AUTHOR = "Touseef Tahir"
RAW_FILENAME = "50-Thousands-Properties- dataset.xlsx"

MIN_AREA_MARLA = 2
MAX_AREA_MARLA = 40
MIN_PRICE_PKR = 1_000_000
MAX_PRICE_PKR = 300_000_000
MIN_PRICE_PER_MARLA = 500_000
MAX_PRICE_PER_MARLA = 15_000_000
MIN_ROWS_FOR_NAMED_LOCATION = 100
SQFT_PER_MARLA = 272.25

# Societies whose short name is not just the part before the first comma
# with a trailing descriptor stripped.
SHORT_NAME_OVERRIDES = {
    "Askari Houses": "Askari",
    "AWT Army Welfare Trust": "AWT",
}

_STRIP_SUFFIXES = (
    " Cooperative Housing Society",
    " Housing Society",
    " Housing Scheme",
    " Society - PAEC",
    " Society",
    " Scheme",
    " Houses",
)


def short_name(society: str) -> str:
    """Turn a full source society name into a short display name."""
    head = society.split(",", 1)[0].strip()
    if head in SHORT_NAME_OVERRIDES:
        return SHORT_NAME_OVERRIDES[head]
    for suffix in _STRIP_SUFFIXES:
        if head.endswith(suffix):
            head = head[: -len(suffix)].strip()
            break
    return head


def build_dataset(source_path: Path) -> pd.DataFrame:
    """Read the raw Zenodo file and return the clean houses frame."""
    raw = pd.read_excel(source_path, sheet_name="Data of Lahore")
    steps = [("raw rows", len(raw))]

    houses = raw[raw["Type"] == 0].copy()
    steps.append(("Type 0 (houses)", len(houses)))

    houses = houses[(houses["Area"] >= MIN_AREA_MARLA)
                    & (houses["Area"] <= MAX_AREA_MARLA)]
    steps.append((f"area {MIN_AREA_MARLA}-{MAX_AREA_MARLA} marla", len(houses)))

    houses = houses[(houses["Price"] >= MIN_PRICE_PKR)
                    & (houses["Price"] <= MAX_PRICE_PKR)]
    steps.append(("price Rs 10 lakh - Rs 30 crore", len(houses)))

    houses["price_per_marla"] = houses["Price"] / houses["Area"]
    houses = houses[(houses["price_per_marla"] >= MIN_PRICE_PER_MARLA)
                    & (houses["price_per_marla"] <= MAX_PRICE_PER_MARLA)]
    steps.append(("price per marla Rs 5 lakh - Rs 1.5 crore", len(houses)))

    before = len(houses)
    houses = houses.drop_duplicates(
        subset=["Society Name", "Area", "Price", "Lat", "Lon"])
    steps.append((f"repeated listings removed ({before - len(houses)})",
                  len(houses)))

    houses["location"] = houses["Society Name"].map(short_name)
    counts = houses["location"].value_counts()
    named = set(counts[counts >= MIN_ROWS_FOR_NAMED_LOCATION].index)
    houses["location"] = houses["location"].where(
        houses["location"].isin(named), "Other")
    steps.append((f"named locations ({len(named)}) + Other", len(houses)))

    clean = pd.DataFrame({
        "location": houses["location"],
        "area_marla": houses["Area"],
        "area_sqft": (houses["Area"] * SQFT_PER_MARLA).round(2),
        "price_pkr": houses["Price"].astype(int),
        "utilities": houses[["Severage", "Electricity", "Sui Gas",
                             "Water Supply", "Boundary Wall",
                             "Security"]].sum(axis=1).astype(int),
        "near_airport": houses["Airport"].astype(int),
        "near_school": houses["School"].astype(int),
        "near_bank": houses["Bank"].astype(int),
        "year_listed": houses["Uploaded"].astype(int),
    }).sort_values(["location", "area_marla", "price_pkr"]).reset_index(drop=True)
    return clean, steps


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Build data/lahore_houses.csv from the Zenodo download.")
    parser.add_argument("--source", type=Path,
                        default=Path("data/raw") / RAW_FILENAME,
                        help="Path to the downloaded .xlsx file.")
    parser.add_argument("--out", type=Path,
                        default=Path("data/lahore_houses.csv"),
                        help="Where to write the clean CSV.")
    args = parser.parse_args(argv)
    if not args.source.exists():
        print(f"Raw file not found: {args.source}")
        print(f"Download '{RAW_FILENAME}' from {SOURCE_URL}")
        print(f"({SOURCE_LICENCE}, {SOURCE_AUTHOR}, DOI {SOURCE_DOI})")
        print("and put it in data/raw/, then run this script again.")
        return 2
    clean, steps = build_dataset(args.source)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(args.out, index=False)
    for label, count in steps:
        print(f"{label:45s} {count:>6,}")
    print(f"Wrote {args.out} ({len(clean):,} rows, "
          f"{clean['location'].nunique()} locations).")
    return 0


if __name__ == "__main__":
    sys.exit(main())

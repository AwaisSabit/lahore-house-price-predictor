# Data note — `lahore_houses.csv`

## Source

Real listings, not hand-written data. The file is a cleaned cut of:

- **Dataset:** "Exploring Data-driven Real Estate Price Prediction in a
  Developing Country: The Case of Pakistan"
- **Author:** Touseef Tahir
- **Where:** Zenodo record 17476038 — https://zenodo.org/records/17476038
- **DOI:** 10.5281/zenodo.17476038
- **Licence:** CC-BY-4.0 (reuse allowed with attribution; this note and
  the README carry it)
- **What it is:** 50,523 property listings scraped from Zameen.com,
  Lahore, 2020–2024 (mostly 2022–2023). Columns in the source include
  society, area, price, utilities, nearby facilities and listing year.

The raw file is `50-Thousands-Properties- dataset.xlsx` (5.2 MB). It is
not committed: it is binary, and the snapshot push carries text files
only. Download it from the Zenodo link above into `data/raw/` and run
`python scripts/build_dataset.py` to rebuild this file.

## Cleaning (see `scripts/build_dataset.py`)

| Step | Rows left |
| --- | --- |
| Raw rows | 50,523 |
| Type 0 only (houses, see below) | 28,335 |
| Plot size 2–40 marla | 27,961 |
| Price Rs 10 lakh – Rs 30 crore | 27,925 |
| Price per marla Rs 5 lakh – Rs 1.5 crore | 27,919 |
| Repeated listings removed | **12,781** |

Repeated listings are rows sharing society, area, price and
coordinates — the same property scraped again. Coordinates in the
source are block-level, so genuinely different houses that share a
society, size and price are kept.

## Columns

| Column | Meaning |
| --- | --- |
| `location` | Short society name, e.g. DHA Defence, Bahria Town, Gulberg. Societies with fewer than 100 rows are grouped as `Other`. |
| `area_marla` | Plot size in marla (1 marla = 272.25 sq ft) |
| `area_sqft` | Same size in square feet, for display |
| `price_pkr` | Asking price in Pakistani rupees |
| `utilities` | How many of the six listed utilities are present (sewerage, electricity, Sui Gas, water supply, boundary wall, security), 0–6 |
| `near_airport`, `near_school`, `near_bank` | Counts of those facilities nearby, as coded in the source |
| `year_listed` | Year the listing was uploaded (2021–2023 for almost all rows) |

## What the data does not have

The source has **no bedrooms, bathrooms, house age or number of
storeys**. The model therefore predicts from size, location, utilities,
nearby facilities and listing year. That is a real limit of this dataset,
not a choice: inventing bedroom counts would have made the data fake.
See the README Limitations section.

## Two honest caveats

1. **Type 0 means "houses" by inference, not by documentation.** The
   source codes property type as 0, 1 and 2 without publishing the key.
   Type 0 was taken as houses because its median price per marla
   (Rs 33.5 lakh) is far above Type 1 (Rs 11.8 lakh), which fits built
   houses carrying construction value on top of land, while Type 1
   fits empty plots. If the key ever says otherwise, this cut is wrong
   and the models must be rebuilt.
2. **Asking prices, not sale prices.** These are the prices sellers
   asked on Zameen.com. A house may have sold for less. The model
   predicts the asking price, and the README says so.

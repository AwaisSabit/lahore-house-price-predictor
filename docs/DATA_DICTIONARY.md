# Data dictionary — `data/lahore_houses.csv`

Every column in the cleaned dataset, with its meaning, units, range
in this file, and where it came from. All ranges below were read off
the file itself, not guessed.

**Source for every column:** "Exploring Data-driven Real Estate
Price Prediction in a Developing Country: The Case of Pakistan" by
Touseef Tahir, Zenodo record 17476038,
DOI 10.5281/zenodo.17476038, licence CC-BY-4.0 — 50,523 Zameen.com
listings for Lahore, 2020–2024, cleaned to 12,781 houses by
`scripts/build_dataset.py`. The full cleaning story is in
`data/DATA_NOTE.md`.

## `location`

- **Meaning:** the housing society / area the house is in, shortened
  to its common name (for example "DHA Defence", "Bahria Town").
  Societies with fewer than 100 rows in the source are grouped
  together as `Other`.
- **Units:** name, no units.
- **Range:** 23 values — 22 named areas plus `Other`. Houses per area:
  DHA Defence 4,535; Bahria Town 1,690; Other 1,112; Johar Town 727;
  Paragon City 416; Bahria Orchard 400; Allama Iqbal Town 399;
  Askari 383; Lake City 328; State Life 312; Cantt 281; Wapda Town
  280; Park View City 246; Al Rehman Garden 221; Model Town 201;
  Gulberg 194; Samanabad 179; Bismillah 178; Al-Kabir Town 177;
  Nasheman-e-Iqbal 167; Pak Arab 138; Military Accounts 117;
  Sabzazar 100.
- **Source:** the source's society column, shortened and grouped as
  above.

## `area_marla`

- **Meaning:** the plot size of the house.
- **Units:** marla. 1 marla = 272.25 square feet, so 10 marla is one
  kanal's half and 20 marla is 1 kanal.
- **Range:** 2 to 40 marla. Median 10 marla. The cleaning step kept
  only plots of 2–40 marla, so this file has nothing smaller or
  larger.
- **Source:** the source's area column, converted to marla.

## `area_sqft`

- **Meaning:** the same plot size as `area_marla`, in square feet,
  for display.
- **Units:** square feet.
- **Range:** 544.5 to 10,890 square feet.
- **Source:** derived in the cleaning script as
  `area_marla × 272.25`, rounded to two decimals. It is not a
  separate measurement — it always matches `area_marla` exactly.

## `price_pkr`

- **Meaning:** the price the seller asked for the house on Zameen.com.
- **Units:** Pakistani rupees.
- **Range:** Rs 1,600,000 to Rs 300,000,000. Median Rs 32,500,000
  (Rs 3.25 crore). The cleaning step kept only prices of Rs 10 lakh
  to Rs 30 crore; the smallest price actually in the file is
  Rs 16 lakh.
- **Source:** the source's price column.
- **Warning:** this is an **asking price, not a sale price**. A house
  may have sold for less. The model predicts the asking price.

## `utilities`

- **Meaning:** how many of the six listed utilities are present at
  the house: sewerage, electricity, Sui Gas, water supply, boundary
  wall, security.
- **Units:** count, 0–6.
- **Range:** 2 to 6 in this file — no house here has 0 or 1
  utilities. Counts: 6 utilities 10,956 houses; 4 utilities 1,553;
  5 utilities 235; 3 utilities 28; 2 utilities 9. Median 6.
- **Source:** the source's utilities column, counted the same way.

## `near_airport`

- **Meaning:** how many airports the source lists as nearby.
- **Units:** count.
- **Range:** 0 to 2. Counts: 0 airports 1,315 houses; 1 airport
  3,952; 2 airports 7,514.
- **Source:** the source's nearby-facilities coding, as published.
  The source does not say how near "nearby" means.

## `near_school`

- **Meaning:** how many schools the source lists as nearby.
- **Units:** count.
- **Range:** 0 to 1. Counts: 0 schools 11,548 houses; 1 school 1,233.
- **Source:** the source's nearby-facilities coding, as published.
  The source does not say how near "nearby" means.

## `near_bank`

- **Meaning:** how many banks the source lists as nearby.
- **Units:** count.
- **Range:** 0 to 2. Counts: 0 banks 11,951 houses; 1 bank 796;
  2 banks 34.
- **Source:** the source's nearby-facilities coding, as published.
  The source does not say how near "nearby" means.

## `year_listed`

- **Meaning:** the year the listing was uploaded to Zameen.com.
- **Units:** year.
- **Range:** 2017 to 2023. Counts: 2017: 1 house; 2018: 3; 2019: 3;
  2020: 18; 2021: 938; 2022: 10,376; 2023: 1,442. Almost every row
  is from 2021–2023, and most are from 2022.
- **Source:** the source's listing-year column.

## What is not in this file

The source has **no bedrooms, bathrooms, house age or number of
storeys**, so none of those columns exist here and the model cannot
use them. Inventing them would have made the data fake. See the
README Limitations section and `data/DATA_NOTE.md`.

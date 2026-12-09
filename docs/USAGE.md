# Usage guide — `gharprice`

Every command below was run for real against the trained model, and
the output shown is the output it gave. Prices are asking prices from
Zameen.com listings, in Pakistani rupees. The model file
(`models/gharprice.joblib`) is created by `gharprice train`; it is
local-only and is rebuilt by running `train` again.

Install first, from the project folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## `gharprice train` — train all models

Trains the baseline, Linear Regression, Random Forest and Gradient
Boosting on the 12,781 houses, picks the best by held-out average
error, saves it, and writes the comparison report.

```bash
gharprice train
```

```
Training on 12,781 houses...
Best model: Random Forest (held-out MAE 8,318,974 PKR).
Model                    MAE            RMSE          R2    MAPE
----------------------------------------------------------------------
Random Forest            Rs 83.19 lakh  Rs 1.48 crore  0.834  19.7%  CV R2 0.828
Gradient Boosting        Rs 84.99 lakh  Rs 1.49 crore  0.832  21.3%  CV R2 0.827
Baseline (median/marla)  Rs 91.16 lakh  Rs 1.62 crore  0.801  21.8%
Linear Regression        Rs 94.78 lakh  Rs 1.61 crore  0.805  25.3%  CV R2 0.798
Comparison report written to reports/model-comparison.md.
Model saved to models/gharprice.joblib.
```

(The last two lines show the paths inside the project folder.)

## `gharprice predict` — price one house

`--area-marla` and `--location` are required. Optional: `--year`
(default 2023), `--utilities` 0–6 (default 6), `--near-airport`
(default 2), `--near-school` (default 0), `--near-bank` (default 0).
A location that is not one of the 22 named areas is predicted with
the Other-area rate, and the output says so.

A 10 marla house in DHA Defence:

```bash
gharprice predict --area-marla 10 --location DHA
```

```
Predicted price: Rs 4.42 crore (Rs 4,41,53,942)
Price per marla: Rs 44.15 lakh per marla

House: 10 marla in DHA Defence, listed 2023
Utilities connected: 6 of 6; nearby: 2 airport, 0 school, 0 bank
Model: Random Forest (held-out MAE Rs 83.19 lakh (Rs 83,18,974))
So the true asking price is typically within about Rs 83.19 lakh
(Rs 83,18,974) of this figure — not a guarantee.
```

A smaller house with fewer utilities, in Model Town:

```bash
gharprice predict --area-marla 5 --location "Model Town" --utilities 4
```

```
Predicted price: Rs 1.99 crore (Rs 1,99,34,318)
Price per marla: Rs 39.87 lakh per marla

House: 5 marla in Model Town, listed 2023
Utilities connected: 4 of 6; nearby: 2 airport, 0 school, 0 bank
Model: Random Forest (held-out MAE Rs 83.19 lakh (Rs 83,18,974))
So the true asking price is typically within about Rs 83.19 lakh
(Rs 83,18,974) of this figure — not a guarantee.
```

## `gharprice areas` — what each area costs

Lists all 23 locations with their median asking price per marla,
most expensive first, so you can see what an area costs before
predicting a house there.

```bash
gharprice areas
```

```
Median asking price per marla by area (most expensive first):

Area                  Houses  Median per marla
-----------------------------------------------
Askari                   383      Rs 38.5 lakh
DHA Defence             4535      Rs 37.5 lakh
Gulberg                  194     Rs 36.96 lakh
Sabzazar                 100     Rs 34.64 lakh
Paragon City             416        Rs 34 lakh
Lake City                328     Rs 33.67 lakh
Model Town               201      Rs 32.5 lakh
Bahria Town             1690      Rs 32.2 lakh
Johar Town               727        Rs 31 lakh
Al-Kabir Town            177      Rs 30.4 lakh
Pak Arab                 138        Rs 30 lakh
Park View City           246        Rs 30 lakh
Samanabad                179        Rs 30 lakh
Nasheman-e-Iqbal         167      Rs 29.2 lakh
Allama Iqbal Town        399     Rs 29.09 lakh
Wapda Town               280        Rs 29 lakh
Cantt                    281     Rs 28.12 lakh
State Life               312        Rs 28 lakh
Military Accounts        117      Rs 27.78 lakh
Bismillah                178     Rs 26.61 lakh
Bahria Orchard           400     Rs 25.86 lakh
Other                   1112        Rs 25 lakh
Al Rehman Garden         221      Rs 22.5 lakh
```

## `gharprice evaluate` — how good the models are

Retrains on the data and prints the held-out comparison, where the
best model is weakest, and which features drive the price. This is
the honest report: the numbers below are the real ones.

```bash
gharprice evaluate
```

```
Evaluated on 2,557 held-out houses (trained on 10,224).
Model                    MAE            RMSE          R2    MAPE
----------------------------------------------------------------------
Random Forest            Rs 83.19 lakh  Rs 1.48 crore  0.834  19.7%  CV R2 0.828
Gradient Boosting        Rs 84.99 lakh  Rs 1.49 crore  0.832  21.3%  CV R2 0.827
Baseline (median/marla)  Rs 91.16 lakh  Rs 1.62 crore  0.801  21.8%
Linear Regression        Rs 94.78 lakh  Rs 1.61 crore  0.805  25.3%  CV R2 0.798

Where the best model is weakest:
Weakest locations (average error, worst first):
  Gulberg                      Rs 2.06 crore (Rs 2,05,73,735) MAPE 30.8%  (n=34)
  DHA Defence                  Rs 1.41 crore (Rs 1,40,99,049) MAPE 21.5%  (n=904)
  Model Town                   Rs 1.32 crore (Rs 1,31,76,863) MAPE 23.3%  (n=43)
  Cantt                        Rs 1.08 crore (Rs 1,07,93,630) MAPE 27.3%  (n=65)
  Lake City                    Rs 70.29 lakh (Rs 70,28,934) MAPE 14.5%  (n=60)
  Allama Iqbal Town            Rs 59.37 lakh (Rs 59,37,369) MAPE 22.6%  (n=84)
  Bahria Town                  Rs 57.36 lakh (Rs 57,36,439) MAPE 18.9%  (n=351)
  Wapda Town                   Rs 57.26 lakh (Rs 57,25,594) MAPE 16.1%  (n=57)
  Askari                       Rs 55.28 lakh (Rs 55,28,037) MAPE 11.7%  (n=76)
  Johar Town                   Rs 43.44 lakh (Rs 43,43,962) MAPE 18.7%  (n=151)
  State Life                   Rs 42.46 lakh (Rs 42,46,313) MAPE 12.6%  (n=59)
  Bahria Orchard               Rs 37.02 lakh (Rs 37,02,089) MAPE 18.7%  (n=79)
  Samanabad                    Rs 33.08 lakh (Rs 33,07,931) MAPE 21.0%  (n=35)
  Bismillah                    Rs 32.05 lakh (Rs 32,05,298) MAPE 14.7%  (n=35)
  Other                        Rs 31.42 lakh (Rs 31,42,277) MAPE 23.5%  (n=225)
  Paragon City                 Rs 30.39 lakh (Rs 30,39,075) MAPE 10.8%  (n=77)
  Park View City               Rs 23.33 lakh (Rs 23,32,572) MAPE 12.9%  (n=45)
  Al Rehman Garden             Rs 14.32 lakh (Rs 14,31,597) MAPE 14.4%  (n=52)
  Al-Kabir Town                Rs 9.19 lakh (Rs 9,19,073)   MAPE 9.9%  (n=30)

Error by price band:
  under 1 crore   Rs 21.53 lakh (Rs 21,53,441) MAPE 33.4%  (n=222)
  1-2.5 crore     Rs 32.99 lakh (Rs 32,98,571) MAPE 19.2%  (n=795)
  2.5-5 crore     Rs 64.32 lakh (Rs 64,31,997) MAPE 17.2%  (n=763)
  5-10 crore      Rs 1.15 crore (Rs 1,15,48,758) MAPE 16.8%  (n=620)
  over 10 crore   Rs 3.89 crore (Rs 3,88,74,802) MAPE 27.2%  (n=157)

What drives the price (Random Forest feature importances):
  area_marla                    93.0%
  DHA Defence                    1.8%
  near_airport                   1.6%
  year_listed                    1.1%
  Gulberg                        0.4%
  utilities                      0.3%
  Other                          0.3%
  Johar Town                     0.2%
  near_school                    0.2%
  Bahria Town                    0.2%
```

Size dominates: area alone accounts for 93% of the Random Forest's
splits. That is why two houses of the same size in the same area get
similar predictions.

## `gharprice demo` — five example houses

Predicts prices for five typical Lahore houses and shows the model
comparison, for a quick look at what the tool does.

```bash
gharprice demo
```

```
Lahore house price predictor — demo
Trained on 12,781 real listings (10,224 train, 2,557 test).

Held-out results (houses the models never saw):
Model                    MAE            RMSE          R2    MAPE
----------------------------------------------------------------------
Random Forest            Rs 83.19 lakh  Rs 1.48 crore  0.834  19.7%  CV R2 0.828
Gradient Boosting        Rs 84.99 lakh  Rs 1.49 crore  0.832  21.3%  CV R2 0.827
Baseline (median/marla)  Rs 91.16 lakh  Rs 1.62 crore  0.801  21.8%
Linear Regression        Rs 94.78 lakh  Rs 1.61 crore  0.805  25.3%  CV R2 0.798

Example houses (best model — Random Forest):
  1 kanal house in DHA Defence     Rs 7.17 crore    (Rs 35.85 lakh per marla)
  10 marla house in Bahria Town    Rs 3.93 crore    (Rs 39.32 lakh per marla)
  10 marla house in Gulberg        Rs 4.24 crore    (Rs 42.37 lakh per marla)
  5 marla house in Model Town      Rs 1.96 crore    (Rs 39.29 lakh per marla)
  7 marla house in Johar Town      Rs 2.62 crore    (Rs 37.43 lakh per marla)

Prices are asking prices from Zameen.com listings, in PKR.
```

## `gharprice predict-batch` — price many houses from a CSV

The input CSV needs `area_marla` and `location` columns. The other
inputs are optional and fall back to the defaults when a column is
missing. Rows that fail validation are skipped and counted. The
example file `examples/batch_input.csv` has four houses, including
one in Faisal Town — which is not in the data, so it is predicted
with the Other-area rate and the output says so.

```bash
gharprice predict-batch --input examples/batch_input.csv --output predictions.csv
```

```
Predicted 4 houses, skipped 0 rows.
Predictions written to predictions.csv.
```

`predictions.csv` then holds the input columns plus the predictions:

```csv
area_marla,location,year_listed,utilities,near_airport,near_school,near_bank,predicted_price_pkr,predicted_price,location_used,note
20,DHA Defence,2023,6,2,0,0,71706832.12593411,Rs 7.17 crore,DHA Defence,
10,Bahria Town,2023,6,2,0,0,39324559.16067144,Rs 3.93 crore,Bahria Town,
10,Gulberg,2023,6,2,0,0,42367024.0752993,Rs 4.24 crore,Gulberg,
10,Faisal Town,2023,6,2,0,0,23562985.41093746,Rs 2.36 crore,Other,"Location not in the data, used the Other-area rate."
```

## Help

Every command explains itself:

```bash
gharprice --help
gharprice predict --help
```

## What the data is

The model is trained on 12,781 real Zameen.com listings for Lahore,
2020–2024, from Zenodo record 17476038 (CC-BY-4.0). Every column is
described in `docs/DATA_DICTIONARY.md`, and the cleaning steps and
caveats are in `data/DATA_NOTE.md`. The honest limits — asking prices
not sale prices, no bedrooms or house age in the data, old listings —
are in the README Limitations section.

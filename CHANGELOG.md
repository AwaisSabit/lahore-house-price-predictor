# Changelog

## 1.0.0

The first release: a Lahore house price predictor trained on real
listings, with honest held-out numbers.

- **Real data, not hand-written.** 12,781 Lahore houses from 50,523
  Zameen.com listings (Zenodo record 17476038, CC-BY-4.0), cleaned by
  `scripts/build_dataset.py`. 23 locations, 2020–2024 listings.
- **Four models compared on 2,557 held-out houses:** Random Forest
  (best, MAE Rs 83.19 lakh, R² 0.834), Gradient Boosting, a
  per-location median baseline, and Linear Regression — which loses
  to the baseline, and the README says so.
- **CLI (`gharprice`):** `train`, `predict`, `evaluate`, `demo`,
  `areas`, and `predict-batch`.
- **`areas` command** lists every location with its median asking
  price per marla, most expensive first.
- **Batch prediction** reads houses from a CSV and writes
  predictions back out, with an example file in
  `examples/batch_input.csv`. Invalid rows are skipped and counted.
- **Evaluation shows Random Forest feature importances**, so you can
  see what drives the price — area alone accounts for 93% of the
  model's splits.
- **Usage guide** (`docs/USAGE.md`) with worked examples for every
  command and the real output each one gave.
- **Data dictionary** (`docs/DATA_DICTIONARY.md`) describing every
  column: meaning, units, range, and source.
- **Honest limits:** areas over 40 marla are refused, because the
  training data spans 2–40 marla; unknown locations fall back to the
  Other-area rate and the output says so; predictions are asking
  prices, not sale prices.
- **136 tests, all passing**, across data, features, models,
  evaluation, prediction, demo, batch, CLI, docs, README and
  packaging.

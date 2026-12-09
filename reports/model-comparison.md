# Model comparison — Lahore house prices

Trained on 12,781 real listings (10,224 train, 2,557 test).

Held-out results (houses the models never saw), in PKR:

| Model | MAE | RMSE | R2 | MAPE | CV R2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 8,318,974 | 14,824,244 | 0.834 | 19.7% | 0.828 |
| Gradient Boosting | 8,498,940 | 14,913,778 | 0.832 | 21.3% | 0.827 |
| Baseline (median/marla) | 9,115,794 | 16,208,136 | 0.801 | 21.8% | — |
| Linear Regression | 9,478,423 | 16,050,290 | 0.805 | 25.3% | 0.798 |

Best model: Random Forest (lowest held-out MAE).

These are asking prices from Zameen.com listings, not sale prices. See the README Limitations section.

# v2 results: improved joint Dd2 / HepG2 predictor

Everything below is generated from `reports/v2/*.csv|json` by `python -m tcams.v2_report`.

## Held-out evaluation (695 candidates, 400 scaffold families; scored once, after freezing)

| Model | Dd2 AUC | HepG2 AUC | Both-pass AUC | Joint Brier (lower) | Top-20% precision | Enrichment |
|---|---:|---:|---:|---:|---:|---:|
| L0 v1 network, eligible-only training | 0.754 | 0.799 | 0.785 | 0.562 | 71.9% | 1.77x |
| L1 + all non-candidate compounds (more data) | 0.766 | 0.816 | 0.794 | 0.550 | 71.2% | 1.75x |
| L2 + count fingerprint & descriptors | 0.797 | 0.820 | 0.807 | 0.534 | 75.5% | 1.86x |
| L3 + tuned network | 0.801 | 0.830 | 0.814 | 0.521 | 76.3% | 1.87x |
| L3 tuned random forest | 0.818 | 0.863 | 0.844 | 0.513 | 79.1% | 1.94x |
| L3 tuned gradient boosting | 0.805 | 0.842 | 0.833 | 0.507 | 77.7% | 1.91x |
| L3 tuned logistic | 0.764 | 0.795 | 0.770 | 0.571 | 69.1% | 1.70x |
| L4 ensemble (NN + RF + GBM) | 0.826 | 0.853 | 0.840 | 0.498 | 76.3% | 1.87x |
| L5 ensemble, CV-calibrated (final v2) | 0.826 | 0.853 | 0.840 | 0.486 | 78.4% | 1.93x |
| v1 final model (reported earlier) | 0.735 | 0.767 | 0.769 | 0.589 | 74.1% | 1.82x |
| v1 random forest (reported earlier) | 0.672 | 0.806 | 0.787 | 0.584 | 69.1% | 1.70x |

## Paired scaffold-cluster bootstrap: v2 minus v1 (1,000 replicates, 95% interval)

Same resampled scaffold families for both models. Intervals excluding zero are marked *. Positive is better except for Brier.

| Reference | Metric | Difference | 95% interval |
|---|---|---:|---|
| v1 final model (reported earlier) | dd2_auc | +0.092* | [+0.047, +0.137] |
| v1 final model (reported earlier) | hepg2_auc | +0.085* | [+0.045, +0.134] |
| v1 final model (reported earlier) | both_auc | +0.072* | [+0.035, +0.107] |
| v1 final model (reported earlier) | both_top20_enrichment | +0.106 | [-0.122, +0.310] |
| v1 final model (reported earlier) | joint_brier | -0.103* | [-0.136, -0.069] |
| v1 random forest (reported earlier) | dd2_auc | +0.155* | [+0.095, +0.213] |
| v1 random forest (reported earlier) | hepg2_auc | +0.047* | [+0.017, +0.079] |
| v1 random forest (reported earlier) | both_auc | +0.053* | [+0.018, +0.091] |
| v1 random forest (reported earlier) | both_top20_enrichment | +0.230 | [+0.000, +0.502] |
| v1 random forest (reported earlier) | joint_brier | -0.098* | [-0.131, -0.065] |

## Cross-validation ladder (non-candidate data; mean of 2 repeats x 5 scaffold-grouped folds)

| Step | Dd2 AUC | HepG2 AUC | Both AUC | Joint log loss | Joint Brier | Enrichment |
|---|---:|---:|---:|---:|---:|---:|
| L0 v1 network, eligible-only training | 0.744 | 0.819 | 0.804 | 1.075 | 0.581 | 2.02x |
| L1 + all non-candidate compounds (more data) | 0.748 | 0.841 | 0.815 | 1.048 | 0.568 | 2.09x |
| L2 + count fingerprint & descriptors | 0.757 | 0.849 | 0.821 | 1.028 | 0.558 | 2.08x |
| L3 + tuned network | 0.775 | 0.855 | 0.828 | 1.006 | 0.544 | 2.10x |
| L3 tuned random forest | 0.784 | 0.856 | 0.840 | 1.011 | 0.551 | 2.23x |
| L3 tuned gradient boosting | 0.784 | 0.856 | 0.838 | 0.982 | 0.537 | 2.15x |
| L3 tuned logistic | 0.723 | 0.838 | 0.800 | 1.074 | 0.580 | 1.99x |
| L4 ensemble (NN + RF + GBM) | 0.797 | 0.864 | 0.845 | 0.968 | 0.527 | 2.20x |

## Frozen choices
```json
{
 "nn": {
  "width": 512,
  "layers": 1,
  "dropout": 0.4,
  "lr": 0.0003,
  "wd": 0.1,
  "epochs": 15,
  "batch": 128
 },
 "rf": {
  "leaf": 1,
  "mf": 0.15
 },
 "gbm": {
  "lr": 0.06,
  "leaves": 15,
  "l2": 1.0,
  "mf": 0.1,
  "iters": 300
 },
 "logistic": {
  "C": 0.03
 }
}
```

Ensemble: equal-weight mean of the tuned network, random forest and gradient boosting; temperature 0.784 fitted on out-of-fold CV predictions only.

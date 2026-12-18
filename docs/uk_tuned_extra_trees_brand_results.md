# Tuned Extra Trees — Brand-Level Validation

## Model configuration
- ExtraTreesRegressor with 200 trees.
- min_samples_leaf=2.
- max_features=0.8.
- max_depth=None.
- random_state=42.
- Existing project preprocessing and features reused.

## Evaluation design
- Model fitted using training records only.
- Validation records used for evaluation only.
- Test partition was not loaded.
- Group overlap between training and validation is checked.
- No raw or processed source datasets were modified.

## Dataset
- Training records: 75,922
- Validation records: 16,267
- Brands evaluated: 9

## Overall validation results

| Records | MAE (£) | RMSE (£) | R² | Mean error (£) | Median absolute error (£) | MdAPE (%) |
|---:|---:|---:|---:|---:|---:|---:|
| 16,267 | £1,133.76 | £1,855.98 | 0.9645 | £0.18 | £736.28 | 5.26 |

## Brand-level results

| Brand | Records | Actual median (£) | MAE (£) | RMSE (£) | R² | Mean error (£) | Median absolute error (£) | MdAPE (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Audi | 1,613 | £20,480.00 | £1,539.18 | £2,457.95 | 0.9614 | £-83.27 | £1,022.59 | 5.21 |
| BMW | 1,587 | £19,999.00 | £1,538.46 | £2,591.53 | 0.9461 | £-29.02 | £977.48 | 5.24 |
| Ford | 3,540 | £11,700.00 | £843.25 | £1,168.53 | 0.9390 | £20.66 | £624.44 | 5.55 |
| Hyundai | 736 | £11,995.00 | £904.70 | £1,350.06 | 0.9490 | £6.19 | £552.29 | 5.37 |
| Mercedes-Benz | 2,559 | £22,372.00 | £1,726.16 | £2,693.02 | 0.9450 | £-60.35 | £1,146.72 | 5.23 |
| Skoda | 921 | £12,998.00 | £1,013.96 | £1,427.63 | 0.9467 | £96.93 | £727.36 | 5.76 |
| Toyota | 1,008 | £10,850.50 | £763.61 | £1,247.39 | 0.9605 | £-6.63 | £521.95 | 4.64 |
| Vauxhall | 2,051 | £9,998.00 | £691.17 | £982.92 | 0.9162 | £83.45 | £518.61 | 5.40 |
| Volkswagen | 2,252 | £15,495.00 | £1,034.33 | £1,558.50 | 0.9596 | £2.77 | £700.94 | 4.69 |

## Key observations
- Lowest MAE: Vauxhall (£691.17).
- Highest MAE: Mercedes-Benz (£1,726.16).
- Largest absolute mean error: Skoda (£96.93).
- Positive mean error means overprediction on average.
- Negative mean error means underprediction on average.
- MdAPE is the median absolute percentage error.
- R² is shown as N/A when it is mathematically undefined.

## Interpretation cautions
- These are validation results, not final test results.
- Validation data has been used in earlier model selection.
- Brand comparisons can be affected by sample size, price range,
  model mix and data quality.
- The untouched test partition must be reserved for final evaluation.

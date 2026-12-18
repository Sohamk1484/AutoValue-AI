# UK Random Forest — Brand-Level Validation

## Evaluation design
- Model: RandomForestRegressor, 200 trees.
- Training records used for fitting only.
- Validation records used for evaluation.
- Test partition was not loaded or evaluated.
- Same features and preprocessing as the initial baseline.
- No hyperparameter tuning performed.

## Dataset
- Training records: 75,922
- Validation records: 16,267
- Brands evaluated: 9

## Brand-level results

| Brand | Records | Median actual (£) | MAE (£) | RMSE (£) | R² | Mean error (£) |
|---|---:|---:|---:|---:|---:|---:|
| Audi | 1,613 | £20,480.00 | £1,622.40 | £2,580.04 | 0.9574 | £-134.81 |
| BMW | 1,587 | £19,999.00 | £1,613.88 | £2,608.08 | 0.9454 | £-92.79 |
| Ford | 3,540 | £11,700.00 | £912.41 | £1,265.91 | 0.9285 | £10.01 |
| Hyundai | 736 | £11,995.00 | £901.61 | £1,324.92 | 0.9509 | £27.19 |
| Mercedes-Benz | 2,559 | £22,372.00 | £1,808.17 | £2,913.50 | 0.9357 | £-20.46 |
| Skoda | 921 | £12,998.00 | £1,079.15 | £1,598.40 | 0.9332 | £172.29 |
| Toyota | 1,008 | £10,850.50 | £793.40 | £1,249.14 | 0.9604 | £18.12 |
| Vauxhall | 2,051 | £9,998.00 | £755.58 | £1,118.33 | 0.8915 | £101.01 |
| Volkswagen | 2,252 | £15,495.00 | £1,096.42 | £1,622.77 | 0.9562 | £-6.84 |

## Initial observations
- Highest MAE: Mercedes-Benz (£1,808.17).
- Lowest MAE: Vauxhall (£755.58).
- Positive mean error indicates average overprediction.
- Negative mean error indicates average underprediction.
- R² is calculated independently within each brand.

## Interpretation cautions
- Brand-level metrics are based on this validation partition.
- Differences may reflect sample size, price range, model mix and data quality.
- These results do not establish performance on unseen markets or the untouched test partition.
- No records were removed or altered.

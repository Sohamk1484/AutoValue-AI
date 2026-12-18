# UK Baseline Model Results

## Experiment design
- Market: UK (GBP).
- Training and validation data only.
- Test data was not loaded into the modelling dataset.
- Group-aware split prevents shared vehicle-specification groups from crossing training and validation.
- Imputation, encoding and scaling are fitted within training pipelines only.
- No hyperparameter tuning was performed.

## Dataset sizes
- Training records: 75,922
- Validation records: 16,267
- Training groups: 66,363
- Validation groups: 14,221

## Model results

| Model | MAE (GBP) | RMSE (GBP) | R² |
|---|---:|---:|---:|
| Random Forest | £1,199.44 | £1,962.33 | 0.9603 |
| Ridge Regression | £2,287.59 | £3,756.66 | 0.8546 |
| Training Median Baseline | £6,816.78 | £10,081.83 | -0.0476 |

## Metric interpretation
- MAE: average absolute prediction error in GBP; lower is better.
- RMSE: penalizes larger prediction errors more heavily; lower is better.
- R²: proportion of validation price variation explained by the model.

## Limitations and next steps
- These are initial baselines, not final model results.
- Results are measured on one validation partition.
- No test-set evaluation has been performed.
- No model tuning or feature selection has been performed.
- Further experiments must preserve group isolation and fit preprocessing on training data only.

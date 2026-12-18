# UK Vehicle Identity Feature Experiment

## Experiment controls
- Same training and validation partitions.
- Same Random Forest settings: 200 trees, min_samples_leaf=2, random_state=42.
- Same numerical features and preprocessing.
- Only vehicle identity categorical representation changes.
- Test partition was not loaded.

## Results

| Variant | MAE (£) | RMSE (£) | R² |
|---|---:|---:|---:|
| Separate brand and model | £1,199.44 | £1,962.33 | 0.9603 |
| Brand plus brand_model | £1,199.84 | £1,964.04 | 0.9602 |
| Combined brand_model | £1,235.95 | £2,012.96 | 0.9582 |

## Best validation result
- Variant: Separate brand and model
- MAE: £1,199.44
- RMSE: £1,962.33
- R²: 0.9603

## Interpretation
- Lower MAE and RMSE indicate smaller prediction errors.
- Higher R² indicates more validation price variation explained.
- A validation winner is not automatically the final model.
- Further checks are required before selecting a final model.
- No test-set evaluation was performed.

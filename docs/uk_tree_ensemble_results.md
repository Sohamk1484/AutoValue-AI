# UK Tree Ensemble Comparison

## Experimental controls
- Same training and validation partitions.
- Same nine model features.
- Same preprocessing pipeline.
- 200 trees per model.
- min_samples_leaf=2.
- random_state=42.
- Test partition was not loaded.

## Results

| Model | MAE (£) | RMSE (£) | R² |
|---|---:|---:|---:|
| Extra Trees | £1,140.60 | £1,844.59 | 0.9649 |
| Random Forest | £1,199.44 | £1,962.33 | 0.9603 |

## Best validation result
- Model: Extra Trees
- MAE: £1,140.60
- RMSE: £1,844.59
- R²: 0.9649

## Limitations
- One fixed validation partition was used.
- These results do not establish final test performance.
- No hyperparameter tuning was performed.
- Further robustness checks are required.

# Tuned Extra Trees — Validation Evaluation

## Configuration
- 200 trees.
- min_samples_leaf=2.
- max_features=0.8.
- max_depth=None.
- random_state=42.
- Training partition used for fitting.
- Separate validation partition used for evaluation.
- Test partition not loaded.

## Results

| Model | MAE (£) | RMSE (£) | R² |
|---|---:|---:|---:|
| Original Random Forest | £1,199.44 | £1,962.33 | 0.9603 |
| Tuned Extra Trees | £1,133.76 | £1,855.98 | 0.9645 |

## Interpretation
- This validation partition has been used in earlier experiments.
- Results are useful for model comparison but are not an unbiased
  estimate of final generalization performance.
- The separate test partition remains untouched.

# UK Extra Trees Final Test Evaluation

## Experimental controls
- Selected Extra Trees configuration was frozen before testing.
- Evaluation model trained on the training partition only.
- Test partition used for final evaluation only.
- Same nine model features and preprocessing pipeline.
- Group leakage checks passed.
- Test records were not used for model fitting.

## Test results

| Metric | Result |
|---|---:|
| MAE | £1,138.86 |
| RMSE | £1,924.69 |
| R² | 0.9607 |

## Dataset sizes
- Training: 75,922
- Validation: 16,267
- Test: 16,350

The test partition was not used for model selection.

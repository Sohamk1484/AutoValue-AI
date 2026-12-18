# UK Extra Trees — Efficient Group-Aware CV

## Experimental design
- Training partition only.
- Three-fold GroupKFold.
- Four predefined configurations.
- 100 trees per model.
- Preprocessing fitted independently in each fold.
- Group isolation checked in every fold.
- No external validation or test targets used.

## Results

| Rank | Leaf | Max features | Max depth | Mean MAE (£) | MAE std (£) | Mean RMSE (£) | Mean R² |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 0.8 | None | £1,182.63 | £12.97 | £2,053.67 | 0.9555 |
| 2 | 2 | 1.0 | None | £1,190.71 | £11.93 | £2,067.42 | 0.9549 |
| 3 | 4 | 1.0 | None | £1,212.09 | £11.11 | £2,119.66 | 0.9526 |
| 4 | 4 | 0.8 | 30 | £1,226.46 | £13.76 | £2,136.33 | 0.9518 |

## Selected configuration
- min_samples_leaf: 2
- max_features: 0.8
- max_depth: nan
- Mean CV MAE: £1,182.63
- MAE standard deviation: £12.97
- Mean CV RMSE: £2,053.67
- Mean CV R²: 0.9555

## Limitations
- Cross-validation is model-selection evidence, not final test performance.
- The separate validation partition remains available for evaluation.
- The final test partition remains untouched.

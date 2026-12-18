# UK Dataset Split Report

## Split design
- Strategy: group-aware 70/15/15 train/validation/test.
- Random state: 42.
- Groups are assigned as indivisible units.
- Stratification uses brand and within-brand group median-price quartile.
- Price is used for stratification only, never as a model feature.
- All preprocessing must be fitted on training data only.
- The test set must remain untouched until final model evaluation.

## Dataset summary
- Records: 108,539
- Unique groups: 94,805
- Brands: 9

## Partition sizes

| Partition | Records | Record share | Groups |
|---|---:|---:|---:|
| train | 75,922 | 69.95% | 66,363 |
| validation | 16,267 | 14.99% | 14,221 |
| test | 16,350 | 15.06% | 14,221 |

## Price distribution

| Partition | Median price (GBP) |
|---|---:|
| train | £14,700.00 |
| validation | £14,644.00 |
| test | £14,600.00 |

## Leakage and integrity checks
- Every source row receives exactly one assignment.
- Every group belongs to exactly one partition.
- No group overlaps between partitions.
- All brands appear in every partition.
- Feature and target CSV files are not modified.
- The split assignment is metadata, not a model feature.

## Evaluation policy
- Train: model fitting.
- Validation: model selection and tuning.
- Test: final evaluation only, after decisions are complete.

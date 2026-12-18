# UK Feature Engineering Report

## Dataset summary
- Source datasets: 11
- Total records: 108,539
- Prediction target: `price` (GBP)
- Reference year for vehicle age: 2020
- Model input features: 10
- Unique leakage-control groups: 94,805

## Features created

`brand`, `model`, `brand_model`, `vehicle_age`, `transmission`, `mileage`, `fuel_type`, `engine_size`, `tax`, `mpg`

## Missing values in model inputs

| Feature | Missing records |
|---|---:|
| brand | 0 |
| model | 0 |
| brand_model | 0 |
| vehicle_age | 0 |
| transmission | 0 |
| mileage | 0 |
| fuel_type | 0 |
| engine_size | 0 |
| tax | 9,353 |
| mpg | 9,353 |

## Important data-quality observations
- Zero engine-size records retained: 286
- Zero-tax records retained: 6,294
- Extreme MPG records (below 10 or above 200): 117
- Records with missing tax: 9,353
- Records with missing MPG: 9,353

## Leakage safeguards
- Price is stored separately as the prediction target.
- Source-file metadata is stored separately from model inputs.
- Group IDs use vehicle specifications and exclude price.
- Year is represented by vehicle_age; both are not used together.
- No imputation, encoding, scaling, outlier removal or row deletion is performed here.
- Missing tax and MPG values are preserved.

## Important limitations
- Group IDs are intended for group-aware dataset splitting.
- Train-fitted imputation and encoding must happen later, using training data only.
- Feature usefulness must be tested through validation; this report does not claim model performance.

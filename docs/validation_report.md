# UK Processed Dataset Validation Report

Consolidated validation of the 11 standard processed UK vehicle datasets against raw source files, quarantined records, and the canonical UK schema.

## Dataset Summary

| Dataset | Status | Raw Rows | Processed Rows | Quarantined Rows | Errors | Warnings |
|---|---|---:|---:|---:|---:|---:|
| audi.csv | PASS WITH WARNINGS | 10668 | 10668 | 0 | 0 | 6 |
| bmw.csv | PASS WITH WARNINGS | 10781 | 10781 | 0 | 0 | 9 |
| cclass.csv | PASS WITH WARNINGS | 3899 | 3899 | 0 | 0 | 6 |
| focus.csv | PASS WITH WARNINGS | 5454 | 5454 | 0 | 0 | 5 |
| ford.csv | PASS WITH WARNINGS | 17965 | 17964 | 1 | 0 | 5 |
| hyundi.csv | PASS WITH WARNINGS | 4860 | 4860 | 0 | 0 | 5 |
| merc.csv | PASS WITH WARNINGS | 13119 | 13119 | 0 | 0 | 9 |
| skoda.csv | PASS WITH WARNINGS | 6267 | 6267 | 0 | 0 | 5 |
| toyota.csv | PASS WITH WARNINGS | 6738 | 6738 | 0 | 0 | 5 |
| vauxhall.csv | PASS WITH WARNINGS | 13632 | 13632 | 0 | 0 | 7 |
| vw.csv | PASS WITH WARNINGS | 15157 | 15157 | 0 | 0 | 5 |

## Validation Errors

- No validation errors detected.

## Quarantined Records

| Source File | Source Row Index | Source Line Number | Model | Year | Price | Quarantine Reason |
|---|---:|---:|---|---:|---:|---|
| ford.csv | 17726 | 17728 | Fiesta | 2060 | 6495 | year > 2026 (impossible future year from raw source) |

## Warnings and Review Flags

- **audi.csv:** duplicates: 103 exact duplicate row(s)
- **audi.csv:** mileage: 385 value(s) below 1,000
- **audi.csv:** mileage: 1 extreme value(s) above 200,000
- **audi.csv:** price: 18 high value(s) at or above GBP 100,000
- **audi.csv:** engine_size: 57 zero value(s) (Diesel: 16, Petrol: 41)
- **audi.csv:** engine_size: 1 value(s) above 6.0L
- **bmw.csv:** duplicates: 117 exact duplicate row(s)
- **bmw.csv:** mileage: 936 value(s) below 1,000
- **bmw.csv:** mileage: 1 extreme value(s) above 200,000
- **bmw.csv:** price: 1 high value(s) at or above GBP 100,000
- **bmw.csv:** engine_size: 47 zero value(s) (Diesel: 9, Electric: 2, Hybrid: 33, Petrol: 3)
- **bmw.csv:** engine_size: 7 non-zero value(s) below 0.8L
- **bmw.csv:** engine_size: 2 value(s) above 6.0L
- **bmw.csv:** mpg: 14 unusually low value(s) below 10
- **bmw.csv:** mpg: 43 extreme value(s) above 200
- **cclass.csv:** duplicates: 102 exact duplicate row(s)
- **cclass.csv:** year: 1 vehicle(s) before 1995
- **cclass.csv:** mileage: 165 value(s) below 1,000
- **cclass.csv:** engine_size: 1 zero value(s) (Diesel: 1)
- **cclass.csv:** engine_size: 9 value(s) above 6.0L
- **cclass.csv:** optional columns absent (allowed by schema): tax, mpg
- **focus.csv:** duplicates: 696 exact duplicate row(s)
- **focus.csv:** mileage: 111 value(s) below 1,000
- **focus.csv:** price: 1 unusually low value(s) below GBP 500
- **focus.csv:** engine_size: 12 zero value(s) (Diesel: 3, Petrol: 9)
- **focus.csv:** optional columns absent (allowed by schema): tax, mpg
- **ford.csv:** duplicates: 154 exact duplicate row(s)
- **ford.csv:** mileage: 453 value(s) below 1,000
- **ford.csv:** price: 1 unusually low value(s) below GBP 500
- **ford.csv:** engine_size: 51 zero value(s) (Diesel: 5, Hybrid: 1, Petrol: 45)
- **ford.csv:** mpg: 5 extreme value(s) above 200
- **hyundi.csv:** duplicates: 86 exact duplicate row(s)
- **hyundi.csv:** mileage: 241 value(s) below 1,000
- **hyundi.csv:** engine_size: 47 zero value(s) (Diesel: 16, Petrol: 31)
- **hyundi.csv:** mpg: 4 unusually low value(s) below 10
- **hyundi.csv:** mpg: 3 extreme value(s) above 200
- **merc.csv:** duplicates: 259 exact duplicate row(s)
- **merc.csv:** year: 1 vehicle(s) before 1995
- **merc.csv:** mileage: 611 value(s) below 1,000
- **merc.csv:** mileage: 2 extreme value(s) above 200,000
- **merc.csv:** price: 29 high value(s) at or above GBP 100,000
- **merc.csv:** engine_size: 12 zero value(s) (Diesel: 9, Other: 1, Petrol: 2)
- **merc.csv:** engine_size: 13 value(s) above 6.0L
- **merc.csv:** mpg: 4 unusually low value(s) below 10
- **merc.csv:** mpg: 3 extreme value(s) above 200
- **skoda.csv:** duplicates: 79 exact duplicate row(s)
- **skoda.csv:** mileage: 310 value(s) below 1,000
- **skoda.csv:** mileage: 3 extreme value(s) above 200,000
- **skoda.csv:** engine_size: 5 zero value(s) (Diesel: 2, Petrol: 3)
- **skoda.csv:** mpg: 5 extreme value(s) above 200
- **toyota.csv:** duplicates: 39 exact duplicate row(s)
- **toyota.csv:** mileage: 177 value(s) below 1,000
- **toyota.csv:** engine_size: 6 zero value(s) (Hybrid: 2, Petrol: 4)
- **toyota.csv:** mpg: 11 unusually low value(s) below 10
- **toyota.csv:** mpg: 21 extreme value(s) above 200
- **vauxhall.csv:** duplicates: 374 exact duplicate row(s)
- **vauxhall.csv:** year: 1 vehicle(s) before 1995
- **vauxhall.csv:** mileage: 792 value(s) below 1,000
- **vauxhall.csv:** mileage: 1 extreme value(s) above 200,000
- **vauxhall.csv:** price: 3 unusually low value(s) below GBP 500
- **vauxhall.csv:** engine_size: 33 zero value(s) (Diesel: 5, Hybrid: 2, Petrol: 26)
- **vauxhall.csv:** mpg: 3 extreme value(s) above 200
- **vw.csv:** duplicates: 264 exact duplicate row(s)
- **vw.csv:** mileage: 877 value(s) below 1,000
- **vw.csv:** mileage: 1 extreme value(s) above 200,000
- **vw.csv:** engine_size: 15 zero value(s) (Diesel: 7, Petrol: 8)
- **vw.csv:** mpg: 1 unusually low value(s) below 10

## Threshold Rationale

| Check | Rule / Threshold | Classification | Rationale |
|---|---|---|---|
| Future years | `year > 2026` | Error | Exceeds current calendar year (2026); quarantined during cleaning rather than guessed or silently deleted. |
| Post-collection years | `2020 < year <= 2026` | Warning | UK source collection ends at 2020. |
| Old vehicle years | `year < 1995` | Warning | Flags rare classic or placeholder years (e.g., 1970) for review without rejecting them. |
| Low mileage | `mileage < 1,000` | Warning | May represent delivery-mileage or nearly-new vehicles. |
| Extreme mileage | `mileage > 200,000` | Warning | Rare high-mileage outliers flagged for review. |
| Unusual prices | `0 < price < 500` or `price >= 100,000` | Warning | Surfacing budget outliers, luxury vehicles, and potential placeholder prices without rejecting valid cars. |
| Zero engine sizes | `engine_size == 0` | Warning | Broken down by `fuel_type`; Petrol/Diesel require variant review while Electric may be legitimate. |
| Unusual engine sizes | `0 < engine_size < 0.8` or `engine_size > 6.0` | Warning | Covers rare small range-extenders (0.6L), large V8/V12 models (up to 6.6L), and cc-scale errors. |
| High road tax | `tax > 600` | Warning | Observed UK VED spans GBP 0-580; GBP 0 tax is valid for low-emission cars. |
| Extreme MPG | `mpg < 10` or `mpg > 200` | Warning | Flags implausibly low values and high Hybrid/Electric WLTP figures. |
| Exact duplicates | Identical processed rows | Warning | Reported for awareness; matching specs are not deleted without vehicle IDs. |

## Summary

- Files inspected: 11
- Total raw rows: 108540
- Total processed ML-ready rows: 108539
- Total quarantined rows: 1
- Row-count reconciliation (`processed + quarantined == raw`): 108539 + 1 = 108540 (raw: 108540)
- Total validation errors: 0
- Total warning/review entries: 67
- Validation outcome: PASSED

Review warnings are not automatic rejection rules.
Quarantined records are excluded from ML-ready processed datasets and preserved separately for traceability.

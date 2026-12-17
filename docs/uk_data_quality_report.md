# UK Dataset Quality Report

Automated inspection of 11 standard UK datasets.

| Dataset | Rows | Raw Rows | Quarantined | Missing | Duplicates | Zero engine | Low mileage | Year > 2020 | Model whitespace |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| audi.csv | 10668 | 10668 | 0 | 0 | 103 | 57 | 385 | 0 | 0 |
| bmw.csv | 10781 | 10781 | 0 | 0 | 117 | 47 | 936 | 0 | 0 |
| cclass.csv | 3899 | 3899 | 0 | 0 | 102 | 1 | 165 | 0 | 0 |
| focus.csv | 5454 | 5454 | 0 | 0 | 696 | 12 | 111 | 0 | 0 |
| ford.csv | 17964 | 17965 | 1 | 0 | 154 | 51 | 453 | 0 | 0 |
| hyundi.csv | 4860 | 4860 | 0 | 0 | 86 | 47 | 241 | 0 | 0 |
| merc.csv | 13119 | 13119 | 0 | 0 | 259 | 12 | 611 | 0 | 0 |
| skoda.csv | 6267 | 6267 | 0 | 0 | 79 | 5 | 310 | 0 | 0 |
| toyota.csv | 6738 | 6738 | 0 | 0 | 39 | 6 | 177 | 0 | 0 |
| vauxhall.csv | 13632 | 13632 | 0 | 0 | 374 | 33 | 792 | 0 | 0 |
| vw.csv | 15157 | 15157 | 0 | 0 | 264 | 15 | 877 | 0 | 0 |

## Overall Summary

- Processed ML-Ready Rows: 108539
- Raw Rows: 108540
- Quarantined Rows: 1
- Missing: 0
- Duplicates: 2273
- Zero Engine: 286
- Low Mileage: 5058
- Future Year (> 2020): 0
- Model Whitespace: 0

## Zero Engine-Size Breakdown by Fuel Type

- Diesel: 73
- Electric: 2
- Hybrid: 38
- Other: 1
- Petrol: 172

## Investigation Notes

- Low mileage means below 1,000; these records are not automatically invalid.
- Zero engine sizes require fuel-type and vehicle-variant review.
- Impossible future years (> 2026) are quarantined into `data/quarantine/uk/` rather than guessed or silently deleted.
- Raw row counts reconcile with processed plus quarantined row counts (`raw = processed + quarantined`).
- Exact duplicate rows are reported, not automatically deleted.
- Model whitespace is reported for standardisation.
- Original raw datasets remain unchanged.

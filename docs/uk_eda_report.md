# UK Used-Car Exploratory Data Analysis (EDA) Report

Automated exploratory analysis of the **108,539 ML-ready UK records** across **11 processed datasets** (`data/processed/uk/`). The quarantined `ford.csv` future-year (`2060`) record in `data/quarantine/uk/` is excluded from this primary analysis.

## 1. Executive Summary

- **Dataset scale:** `108,539` records across `13` canonical columns (`9` unique car brands, `195` unique model labels, `50.33` MB in memory).
- **Target (`price`):** Right-skewed (`skewness = 2.29`); median price is **£14,698** (IQR £10,710), mean is **£16,890.22** (std £9,756.26), ranging from £450 to £159,999. Applying `log1p(price)` reduces skewness to `-0.13`.
- **Strongest observed associations:** Newer `year` (`r = 0.498`, `rho = 0.606`), larger `engine_size` (`r = 0.632`), and lower `mileage` (`r = -0.428`, `rho = -0.524`) correlate strongly with higher price.
- **Structural missingness:** `tax` and `mpg` are missing in `9,353` rows (`8.62%`), corresponding strictly to `cclass.csv` (`3,899`) and `focus.csv` (`5,454`). Missing optional values are preserved as `NaN`, not zero.
- **Observed anomalies vs. suspected causes:** None were deleted silently. Observed non-physical/implausible values (`245` Petrol/Diesel `0.0L` engines, two `1970` records predating `M Class`/`Zafira` launch years) and suspected source issues (`BMW 2 Series` at `£123,456`, `17` Mercedes `A Class` `4.0L >= £100k` listings, `34` `< 10` MPG rows, `2,273` exact within-file duplicates) are documented separately without claiming unverified root causes.

## 2. Dataset Overview & Schema

| column | dtype | missing_count | missing_pct | unique_count |
|---|---|---|---|---|
| model | str | 0 | 0.0 | 195 |
| year | int64 | 0 | 0.0 | 28 |
| price | int64 | 0 | 0.0 | 13299 |
| transmission | str | 0 | 0.0 | 4 |
| mileage | int64 | 0 | 0.0 | 42313 |
| fuel_type | str | 0 | 0.0 | 5 |
| engine_size | float64 | 0 | 0.0 | 42 |
| brand | str | 0 | 0.0 | 9 |
| market | str | 0 | 0.0 | 1 |
| currency | str | 0 | 0.0 | 1 |
| source_file | str | 0 | 0.0 | 11 |
| tax | float64 | 9353 | 8.62 | 48 |
| mpg | float64 | 9353 | 8.62 | 208 |

Note: `source_file` tracks CSV provenance only (`11` values) and must **not** be used as a predictive feature.

![Brand and Top Model Distribution](figures/uk_eda/01_brand_and_model_distribution.png)

## 3. Price Analysis (Overall, Log-Transformed, Brand & Fuel)

- **Percentiles (GBP):** `p1` £3,990, `p5` £6,499, `p25` £10,230, `p50` £14,698, `p75` £20,940, `p95` £33,998, `p99` £51,984.96.
- **`log1p(price)` summary:** mean `9.594`, median `9.596`, std `0.532`, skewness `-0.131`.

![Overall and Log1p Price Distribution](figures/uk_eda/02_price_distribution.png)

### Price by Brand

| brand | count | share_pct | median | mean | iqr | min | max |
|---|---|---|---|---|---|---|---|
| Mercedes-Benz | 17018 | 15.68% | £22,505 | £24,463.92 | £11,490 | £650 | £159,999 |
| BMW | 10781 | 9.93% | £20,462 | £22,733.41 | £12,990 | £1,200 | £123,456 |
| Audi | 10668 | 9.83% | £20,200 | £22,896.69 | £12,859.25 | £1,490 | £145,000 |
| Volkswagen | 15157 | 13.96% | £15,497 | £16,838.95 | £10,008 | £899 | £69,994 |
| Skoda | 6267 | 5.77% | £12,998 | £14,275.45 | £8,495 | £995 | £91,874 |
| Hyundai | 4860 | 4.48% | £11,990 | £12,750.13 | £7,733.75 | £1,200 | £92,000 |
| Ford | 23418 | 21.58% | £11,750 | £12,583.28 | £6,576.25 | £495 | £54,995 |
| Toyota | 6738 | 6.21% | £10,795 | £12,522.39 | £6,705 | £850 | £59,995 |
| Vauxhall | 13632 | 12.56% | £9,999 | £10,406.46 | £4,681.75 | £450 | £52,489 |

![Price by Brand and Fuel Type](figures/uk_eda/03_price_by_brand_and_fuel.png)

## 4. Vehicle Year & Collection-Reference Age

- **Collection reference note:** In-memory `vehicle_age` is calculated as `2020 - year` because the UK source collection runs through `2020` (not the present calendar year `2026`).
- **Collinearity warning:** `year` and `vehicle_age` are exact linear inverses (`r = -1.0`, `rho = -1.0`). A model must **not** use both simultaneously: if `vehicle_age` is selected, exclude `year`, and vice versa.
- **Year & age range:** `year` spans `1970` to `2020` (median `2017`, IQR `3`); `vehicle_age` spans `0` to `50` years (median `3`).
- **Pre-1995 records preserved for inspection (note: `1970` predates `M Class` 1997 and `Zafira` 1999 model launches; root cause is unverified):**

| source_file | brand | model | year | price | mileage | fuel_type | engine_size |
|---|---|---|---|---|---|---|---|
| merc.csv | Mercedes-Benz | M Class | 1970 | £24,999 | 14000 | Diesel | 0.0 |
| vauxhall.csv | Vauxhall | Zafira | 1970 | £10,495 | 37357 | Petrol | 1.4 |
| cclass.csv | Mercedes-Benz | C Class | 1991 | £4,450 | 170000 | Petrol | 3.0 |

![Year Distribution and Price Depreciation](figures/uk_eda/04_year_and_age_depreciation.png)

## 5. Mileage Analysis

- **Summary:** mean `23,025.64` miles, median `17,265` miles (IQR `24,744.5`), min `1`, max `323,000`.
- **Low-mileage cohort (`< 1,000` mi):** `5,058` records, of which `4,904` (`97.0%`) are `2019–2020` nearly-new/pre-registered vehicles.
- **High-mileage tail (`> 200,000` mi):** `9` Diesel vehicles (`212,000–323,000` miles).

| cohort | count | median_price | mean_price | share_pct |
|---|---|---|---|---|
| < 1,000 | 5058 | £22,993 | £25,427.11 | 4.66% |
| 1,000 - 9,999 | 29445 | £20,999 | £22,989.95 | 27.13% |
| 10,000 - 29,999 | 43292 | £13,698 | £15,308.00 | 39.89% |
| 30,000 - 59,999 | 23931 | £11,698 | £12,705.70 | 22.05% |
| 60,000 - 99,999 | 5888 | £8,896.50 | £9,411.72 | 5.42% |
| 100,000 - 200,000 | 916 | £5,495 | £5,956.69 | 0.84% |
| > 200,000 | 9 | £2,750 | £5,750.33 | 0.01% |

![Mileage Distribution and Price vs Mileage](figures/uk_eda/05_mileage_distribution_and_price.png)

## 6. Engine Size & Zero Engine-Size Breakdown

- **Summary:** mean `1.66L`, median `1.6L` (IQR `0.8L`), min `0.0L`, max `6.6L`.
- **Small & large non-zero extremes:** `7` records at `0.6L` (BMW `i3` range-extender) and `25` records `> 6.0L` (`6.2L` AMG Mercedes, `6.3L` Audi `A8`, `6.6L` BMW `7 Series`).
- **Zero engine-size records (`286` total):**

| fuel_type | zero_engine_count |
|---|---|
| Petrol | 172 |
| Diesel | 73 |
| Hybrid | 38 |
| Electric | 2 |
| Other | 1 |

![Engine Size Distribution and Median Price](figures/uk_eda/06_engine_size_and_price.png)

## 7. Fuel Type, Transmission & Brand Mix

### Price by Fuel Type

| fuel_type | count | share_pct | median | mean | iqr |
|---|---|---|---|---|---|
| Hybrid | 3229 | 2.97% | £18,299 | £19,261.14 | £8,500 |
| Diesel | 45177 | 41.62% | £17,000 | £19,197.87 | £11,449 |
| Electric | 6 | 0.01% | £16,687.50 | £16,645.33 | £2,980.50 |
| Other | 253 | 0.23% | £16,249 | £17,501.78 | £10,960 |
| Petrol | 59874 | 55.16% | £12,490 | £15,018.60 | £9,049 |

### Price by Transmission

| transmission | count | share_pct | median | mean | iqr |
|---|---|---|---|---|---|
| Semi-Auto | 24903 | 22.94% | £22,495 | £24,296.49 | £11,620 |
| Automatic | 22318 | 20.56% | £19,290.50 | £21,488.76 | £12,000 |
| Other | 10 | 0.01% | £14,749 | £15,796.70 | £5,428.75 |
| Manual | 61308 | 56.48% | £11,298 | £12,208.00 | £6,300 |

![Fuel and Transmission Analysis](figures/uk_eda/07_fuel_and_transmission_analysis.png)

![Brand by Fuel Type Cross-Tabulation](figures/uk_eda/08_brand_by_fuel_crosstab.png)

## 8. Road Tax & MPG (Including Missingness)

- **Present vs. missing:** `99,186` rows have `tax` and `mpg`; `9,353` rows (`cclass.csv` and `focus.csv`) are `NaN`.
- **Road tax (`tax`):** median `£145` (IQR `£20`), max `£580`; `6,294` vehicles are in the £0 VED band.
- **Fuel economy (`mpg`):** median `54.3` MPG (IQR `15.7`), min `0.3`, max `470.8`.
- **Flagged MPG groups preserved:** `34` records with `mpg < 10` (suspected unit or scraping anomalies such as `0.3`, `1.1`, `2.8`, `5.5`, `6.0`, `8.8`; cause unverified) and `83` records with `mpg > 200` (Hybrid/Electric WLTP ratings).

![Road Tax and MPG Analysis](figures/uk_eda/09_tax_and_mpg_analysis.png)

## 9. Correlations & Feature Relationships

Correlations below measure linear (`Pearson`) and monotonic (`Spearman`) associations only—**correlation does not establish causation** (for example, newer cars carry lower `mileage` and different `tax` rules simultaneously). Note that `year` and `vehicle_age` show `-1.0` correlation because one is a direct linear inverse of the other; only one should be passed to ML models.

### Pearson Correlation

| feature | price | year | vehicle_age | mileage | engine_size | tax | mpg |
|---|---|---|---|---|---|---|---|
| price | 1.0 | 0.498 | -0.498 | -0.428 | 0.632 | 0.308 | -0.296 |
| year | 0.498 | 1.0 | -1.0 | -0.745 | -0.045 | 0.196 | -0.133 |
| vehicle_age | -0.498 | -1.0 | 1.0 | 0.745 | 0.045 | -0.196 | 0.133 |
| mileage | -0.428 | -0.745 | 0.745 | 1.0 | 0.108 | -0.221 | 0.186 |
| engine_size | 0.632 | -0.045 | 0.045 | 0.108 | 1.0 | 0.278 | -0.248 |
| tax | 0.308 | 0.196 | -0.196 | -0.221 | 0.278 | 1.0 | -0.451 |
| mpg | -0.296 | -0.133 | 0.133 | 0.186 | -0.248 | -0.451 | 1.0 |

### Spearman Correlation

| feature | price | year | vehicle_age | mileage | engine_size | tax | mpg |
|---|---|---|---|---|---|---|---|
| price | 1.0 | 0.606 | -0.606 | -0.524 | 0.574 | 0.318 | -0.393 |
| year | 0.606 | 1.0 | -1.0 | -0.814 | -0.041 | 0.33 | -0.328 |
| vehicle_age | -0.606 | -1.0 | 1.0 | 0.814 | 0.041 | -0.33 | 0.328 |
| mileage | -0.524 | -0.814 | 0.814 | 1.0 | 0.103 | -0.263 | 0.337 |
| engine_size | 0.574 | -0.041 | 0.041 | 0.103 | 1.0 | 0.165 | -0.207 |
| tax | 0.318 | 0.33 | -0.33 | -0.263 | 0.165 | 1.0 | -0.576 |
| mpg | -0.393 | -0.328 | 0.328 | 0.337 | -0.207 | -0.576 | 1.0 |

![Pearson and Spearman Correlation Heatmaps](figures/uk_eda/10_correlation_heatmaps.png)

## 10. Known Anomaly Sensitivity & Duplicate Overlap Analysis

All diagnostic comparisons below are **non-destructive** (no records were removed):

| anomaly | status | scope | count | before | after |
|---|---|---|---|---|---|
| BMW 2 Series at GBP 123,456 | Suspected placeholder/entry error (cause unverified) | BMW 2 Series price | 1 | mean £19,539.37, max £123,456, std £6,080.25 | mean £19,454.75, max £37,989, std £5,309.57 |
| 17 Mercedes A-Class 4.0L >= GBP 100k | Suspected model misclassification (unverified) | Mercedes-Benz A Class price | 17 | mean £19,849.60, max £140,319, std £11,183.56 | mean £19,175.97, max £99,950, std £7,512.55 |
| Two 1970 records (M Class, Zafira) | Implausible model-year records (predate 1997/1999 launches; cause unverified) | Dataset year / vehicle_age | 2 | min year 1970, max age 50 | min year 1991, max age 29 |
| Petrol/Diesel engine_size == 0.0 | Non-physical displacement (likely missing or unrecorded) | Petrol & Diesel engine_size | 245 | min 0.0L, mean 1.658L, std 0.562L | min 1.0L, mean 1.662L, std 0.557L |
| 34 records with mpg < 10 | Suspected unit or scraping anomalies (cause unverified) | MPG distribution & price corr | 34 | min 0.3, mean 55.17, r(price,mpg)=-0.296 | min 11.0, mean 55.18, r(price,mpg)=-0.295 |
| 2,273 exact in-file duplicates | Uncertain (beyond first occurrence; no VIN; matching specs do not prove same vehicle) | Overall price & focus.csv count | 2273 | mean £16,890.22, median £14,698, focus n=5,454 | mean £16,863.12, median £14,578.50, focus n=4,758 |

![Known Anomaly Diagnostic Counts](figures/uk_eda/11_anomaly_sensitivity.png)

### Duplicate & Cross-File Specification Overlap

Because these datasets lack a unique vehicle identifier (VIN or registration), **matching specifications do not prove that two records represent the same physical vehicle**. Below, `duplicated_beyond_first` counts excess rows after retaining the first occurrence (`keep='first'`), `total_rows_in_dup_groups` counts every row participating in a repeated group (`keep=False`), and `distinct_dup_groups` counts unique repeated specification keys:

| scope | duplicated_beyond_first | total_rows_in_dup_groups | distinct_dup_groups | interpretation |
|---|---|---|---|---|
| Within-file exact rows (13 columns) | 2,273 | 3,482 | Computed per file | Identical processed rows inside individual source CSVs (`focus.csv`: 696 of 2,273). |
| Within-file core-8 vehicle specs | 2,474 | 3,830 | Computed per file | Identical `brand, model, year, price, transmission, mileage, fuel_type, engine_size` inside individual files. |
| Combined core-8 vehicle specs (all 11 files) | 10,331 | 19,343 | 9,012 | Combined repeated core-8 specs across the 108,539-row dataset, ignoring `source_file`, `tax`, and `mpg`. |
| Cross-file core-8 matches (`combined - within`) | 7,857 | 16,266 | 7,857 | Concentrated in `ford.csv`/`focus.csv` (4,324 shared specs) and `merc.csv`/`cclass.csv` (3,533 shared specs); 0 across other 7 brands. |

## 11. Implications, Recommendations & Limitations

### Feature-Engineering Implications
- Compute `vehicle_age` relative to `2020` (`2020 - year`) rather than `2026` until mixed-era data is introduced, and **exclude `year` if `vehicle_age` is included** (or exclude `vehicle_age` if `year` is used) because they are perfectly inversely collinear (`r = -1.0`).
- Consider `log1p(price)` target transformation (or RMSLE/MAE-aware objectives) because `price` has skewness `2.29` vs. `-0.13` after `log1p`.
- Encode high-cardinality `model` (`195` labels) with frequency/target-encoding inside CV folds or tree-friendly encoders; never pass `source_file` as a feature.
- Keep `tax` and `mpg` missingness as `NaN` with explicit missingness flags (rather than `0`, which falsely mimics £0 VED tax).
- Add an explicit indicator or imputation experiment for the `245` Petrol/Diesel `engine_size == 0.0` records distinct from Electric/Hybrid.

### Preliminary Modelling & Splitting Recommendations
- Tree-based ensembles (LightGBM/XGBoost/RandomForest/HistGradientBoosting) naturally capture non-linear depreciation, interaction terms (`brand × model × engine_size × year`), and native `NaN` handling for `tax`/`mpg`.
- **Leakage-aware evaluation (do not split randomly alone):** With `10,331` combined core-8 duplicate rows beyond first occurrence (`7,857` across `ford/focus` and `merc/cclass`), random train/test splitting risks specification leakage across train and test (and `tax`/`mpg` `NaN` patterns could proxy `focus.csv`/`cclass.csv`). Evaluate **group-aware splits** grouped by the 8-column core vehicle-specification key (`brand, model, year, price, transmission, mileage, fuel_type, engine_size`) so all rows sharing an identical specification stay together in either train or validation/test, alongside standard stratified/random baselines for comparison.
- Run controlled ablation experiments comparing full data vs. excluding observed implausible or suspected anomalous rows (`BMW 2 Series £123,456`, two `1970` rows, `17` `4.0L` `A Class >= £100k`, `mpg < 10`).

### Limitations & Assumptions
- UK market only (`market == 'UK'`, `currency == 'GBP'`); findings must not be extrapolated to Indian market data.
- No unique vehicle identifier (VIN/registration) exists, so exact duplicates and `ford/focus` or `merc/cclass` overlaps cannot be definitively resolved as physical duplicates.
- Collection year is assumed to be `2020` based on dataset range (`max valid year = 2020`).

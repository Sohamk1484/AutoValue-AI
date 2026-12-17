
# Data Cleaning Decisions

## 1. Source Data Protection
- Original CSV files must never be modified.
- All cleaning operations will produce separate processed datasets.
- UK and Indian datasets must remain separate.

## 2. Completely Blank Records
- Completely blank rows will be excluded from processed datasets.
- Original raw files will remain unchanged.

## 3. Price
- Remove the GBP currency symbol (£).
- Remove thousands separators (commas).
- Convert prices to numeric values.
- Missing prices will not be imputed.

## 4. Mileage
- Primary mileage is the preferred source.
- Secondary mileage must not be copied automatically.
- Values that appear to represent MPG must not be treated as mileage.
- Values below 1,000 require additional scrutiny.
- Uncertain mileage values will remain missing until verified.

## 5. Engine Size
- Investigate both engine-size columns.
- Values expressed in cc must be converted to litres only when their meaning is established.
- Tax-like values must not be treated as engine capacity.
- Unknown or ambiguous values must not be guessed.

## 6. Fuel Type
- Prefer verified categorical fuel information.
- Numeric values must not be treated as fuel categories.
- Preserve missing values when no reliable category is available.

## 7. Duplicate Records
- Exact duplicates and repeated specifications must be investigated separately.
- Identical specifications do not prove identical vehicles.
- No records will be deleted solely because their specifications match.

## 8. Validation
- Validate data types, missing values, allowed categories and realistic ranges.
- Record every cleaning decision.
- Keep unresolved records identifiable for further review.

## 9. Zero Engine-Size Investigation (UK)

Investigation covered all 11 standard UK datasets.

- Total records with engine_size = 0: 286.
- Petrol records: 172.
- Diesel records: 73.
- Hybrid records: 38.
- Electric records: 2.
- Other records: 1.
- All 286 zero values were confirmed in the original raw datasets.
- Raw and processed zero-value counts match across all 11 datasets.
- No zero engine-size values were introduced or removed by the initial cleaning pipeline.

### Treatment decision

- Preserve all original raw values.
- Flag zero engine sizes in Petrol and Diesel records for review.
- Do not automatically replace Hybrid zero values.
- Electric zero values may be legitimate.
- Investigate individual vehicle variants before deciding how to handle ambiguous records.
- Do not silently estimate or impute engine capacity.


## 10. Overlapping Dataset Investigation

The Ford/Focus and Mercedes/C-Class datasets were compared using their common vehicle specification columns.

### Findings

- Ford and Focus share 4,324 distinct matching specifications.
- Mercedes and C-Class share 3,533 distinct matching specifications.
- Focus contains 434 specifications not found in Ford.
- C-Class contains 264 specifications not found in Mercedes.
- None of the four source datasets contains a unique vehicle identifier.

### Treatment decision

- Retain all four datasets.
- Do not delete records based solely on matching specifications.
- Preserve source-file information for traceability.
- Do not claim that matching specifications represent identical physical vehicles.
- Revisit deduplication only if reliable vehicle-level identifiers become available.

## 11. Impossible Future Year Quarantine (UK — Ford 2060)

### Findings

- One record in `data/raw/uk/ford.csv` (0-based row index `17726`, CSV line `17728`: `' Fiesta,2060,6495,Automatic,54807,Petrol,205,42.8,1.4'`) has `year = 2060`.
- `year = 2060` exceeds the current calendar year (`2026`) and is an impossible future manufacturing year that originated verbatim in the raw source file.
- Its true registration year cannot be verified: `ford.csv` has no unique vehicle identifier (VIN, registration plate, or listing ID), and the `8` other `1.4L` Automatic Petrol Fiesta records span `2009–2012` (with none after `2012`), so `2060` cannot safely be assumed to be `2016`, `2010`, or `2006`.

### Treatment decision

- Quarantine records with `year > 2026` during `scripts/clean_uk_datasets.py` before writing ML-ready processed datasets, rather than guessing a year or silently deleting the row.
- Preserve the complete original record in `data/quarantine/uk/ford_quarantine.csv` with traceability fields (`source_file`, `source_row_index`, `source_line_number`, `quarantine_reason`).
- Exclude the quarantined record from `data/processed/uk/ford.csv` so an impossible year does not distort price predictions or produce negative vehicle age features.
- Reconcile row counts across raw, processed, and quarantined outputs (`raw_rows = processed_rows + quarantined_rows`): Ford reconciles as `17,965 = 17,964 + 1`, and the 11 standard UK datasets reconcile as `108,540 = 108,539 + 1`.
- Leave `data/raw/uk/ford.csv` completely unchanged and ensure rerunning the cleaning pipeline recreates the quarantine output deterministically without duplicating rows.

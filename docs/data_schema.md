# AutoValue AI — Common Data Schema

## 1. Purpose

This document defines the common data structure that AutoValue AI will use to process used-car datasets from multiple brands.

The original CSV files have different column structures. The data pipeline will standardise these differences into a consistent format before model training.

## 2. Observed Source Columns

The 13 UK dataset files contain the following variations:

### Standard columns

- model
- year
- price
- transmission
- mileage
- fuelType
- tax
- mpg
- engineSize

### Reduced columns

The `cclass.csv` and `focus.csv` files do not contain `tax` and `mpg`.

### Alternative column naming

The `hyundi.csv` file uses `tax(£)` instead of `tax`.

### Unclean dataset columns

The two unclean files contain additional fields:

- fuel type
- engine size
- mileage2
- fuel type2
- engine size2
- reference

These additional fields require investigation before they can be used.

## 3. Proposed Canonical Schema

The following fields define the proposed standard structure.

| Canonical field | Data type | Requirement | Description |
|---|---|---|---|
| brand | string | Required | Vehicle manufacturer |
| model | string | Required | Vehicle model |
| year | integer | Required | Manufacturing year |
| price | numeric | Required | Listed vehicle price |
| transmission | string | Required | Transmission category |
| mileage | numeric | Required | Recorded vehicle mileage |
| fuel_type | string | Required | Fuel category |
| tax | numeric/null | Optional | Vehicle tax value |
| mpg | numeric/null | Optional | Fuel efficiency |
| engine_size | numeric | Required | Engine size |
| currency | string | Required | Currency from source-market configuration |
| market | string | Required | Source market |
| source_file | string | Required | Original CSV filename |

## 4. Column Standardisation Rules

| Source column | Canonical field |
|---|---|
| fuelType | fuel_type |
| fuel type | fuel_type |
| engineSize | engine_size |
| engine size | engine_size |
| tax(£) | tax |
| tax | tax |

The pipeline must preserve missing values as null rather than replacing them with zero.

Optional fields such as tax and mpg must remain null when the source does not provide them.

## 5. Data Provenance

The following fields will be added by the pipeline rather than assumed to exist in the original CSV files:

- brand
- currency
- market
- source_file

Brand information should be determined from verified source metadata or an explicit dataset configuration.

Currency and market must be assigned using verified source information.

## 6. Data Quality Rules

Before a dataset is used for machine learning, the pipeline should check:

1. Missing required values.
2. Invalid or non-numeric prices.
3. Invalid manufacturing years.
4. Invalid mileage and engine-size values.
5. Inconsistent category names.
6. Duplicate records.
7. Differences between source schemas.

Records that fail validation should be reported and investigated rather than silently deleted.

## 7. Important Notes

- Original raw CSV files must remain unchanged.
- Different source schemas must be converted into the canonical schema.
- Missing optional values must not be treated as zero.
- The `reference` column in unclean datasets must not be assumed to be a unique vehicle identifier without investigation.
- Units and currency must be verified before standardisation.
- UK and Indian market datasets must be processed separately.

## 8. Implementation Status

**Status:** Schema design documented. Data validation and standardisation are pending implementation.
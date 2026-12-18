
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "uk"

FILES = [
    "unclean cclass.csv",
    "unclean focus.csv",
]


def numeric_series(series):
    """Convert formatted numeric values without modifying the source."""
    cleaned = (
        series.astype("string")
        .str.replace(",", "", regex=False)
        .str.replace("£", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


def inspect_dataset(filename):
    path = RAW_DATA_DIR / filename

    print("\n" + "=" * 75)
    print(f"DATA QUALITY INSPECTION: {filename}")
    print("=" * 75)

    if not path.exists():
        print("ERROR: File not found:", path)
        return

    df = pd.read_csv(path)

    print("\n1. BASIC INFORMATION")
    print("-" * 50)
    print("Rows:", len(df))
    print("Columns:", len(df.columns))
    print("Column names:", list(df.columns))

    blank_mask = df.isna().all(axis=1)
    blank_rows = int(blank_mask.sum())
    non_empty_df = df.loc[~blank_mask].copy()

    print("\n2. MISSING VALUES")
    print("-" * 50)
    missing = df.isna().sum()
    print(
        missing[missing > 0].to_string()
        if missing.any()
        else "No missing values."
    )
    print("Completely blank rows:", blank_rows)
    print("Non-empty rows:", len(non_empty_df))

    print("\n3. EXACT DUPLICATE ROWS")
    print("-" * 50)
    print("Duplicate rows including blank rows:", df.duplicated().sum())
    print(
        "Duplicate rows excluding completely blank rows:",
        non_empty_df.duplicated().sum(),
    )

    if "price" in df.columns:
        print("\n4. PRICE INSPECTION")
        print("-" * 50)

        price = numeric_series(df["price"])
        invalid = df["price"].notna() & price.isna()

        print("Valid numeric prices:", price.notna().sum())
        print("Missing prices:", df["price"].isna().sum())
        print("Unparsed price values:", invalid.sum())

        if price.notna().any():
            print("Minimum price:", price.min())
            print("Maximum price:", price.max())

        if invalid.any():
            print("Examples of unparsed prices:")
            print(
                df.loc[invalid, "price"]
                .value_counts()
                .head(10)
                .to_string()
            )

    print("\n5. MILEAGE INSPECTION")
    print("-" * 50)

    if "mileage" in df.columns and "mileage2" in df.columns:
        mileage = numeric_series(df["mileage"])
        mileage2 = numeric_series(df["mileage2"])

        print("Primary mileage missing:", mileage.isna().sum())
        print("Secondary mileage numeric:", mileage2.notna().sum())

        candidates = mileage.isna() & mileage2.notna()
        candidate_values = mileage2[candidates]

        print("Possible secondary mileage candidates:", candidates.sum())
        print(
            "Exploratory grouping at or below 200:",
            candidate_values.le(200).sum(),
        )
        print(
            "Exploratory grouping between 200 and 999:",
            (
                candidate_values.gt(200)
                & candidate_values.lt(1000)
            ).sum(),
        )
        print(
            "Exploratory grouping at or above 1000:",
            candidate_values.ge(1000).sum(),
        )
        print(
            "Fractional candidates:",
            (candidate_values % 1 != 0).sum(),
        )

        print(
            "Note: These thresholds are exploratory only, "
            "not mileage validity rules."
        )

        print("\nSmallest 10 candidate values:")
        sample = df.loc[
            candidates,
            ["year", "price", "mileage2", "reference"],
        ].copy()
        sample["numeric_mileage2"] = candidate_values

        print(
            sample.sort_values("numeric_mileage2")
            .head(10)
            .drop(columns="numeric_mileage2")
            .to_string(index=False)
        )

    print("\n6. ENGINE SIZE INSPECTION")
    print("-" * 50)

    for column in ["engine size", "engine size2"]:
        if column in df.columns:
            print(f"\n{column}:")
            print("Missing:", df[column].isna().sum())
            print("Most common raw values:")
            print(
                df[column]
                .value_counts(dropna=False)
                .head(12)
                .to_string()
            )

    print("\n7. FUEL TYPE INSPECTION")
    print("-" * 50)

    for column in ["fuel type", "fuel type2"]:
        if column in df.columns:
            print(f"\n{column}:")
            print(
                df[column]
                .value_counts(dropna=False)
                .head(12)
                .to_string()
            )

    print("\n8. REFERENCE INTEGRITY")
    print("-" * 50)

    if "reference" in df.columns:
        references = non_empty_df["reference"].astype("string").str.strip()
        valid_references = references.notna() & references.ne("")

        usable_references = references[valid_references]

        print(
            "Missing references among non-empty rows:",
            (~valid_references).sum(),
        )
        print("Unique non-empty references:", usable_references.nunique())
        print(
            "Duplicate non-empty references:",
            usable_references.duplicated().sum(),
        )
    else:
        print("Reference column not available.")

    print("\n9. REPEATED SPECIFICATION GROUPS")
    print("-" * 50)

    specification_columns = [
        column
        for column in [
            "model",
            "year",
            "price",
            "transmission",
            "mileage",
            "mileage2",
            "fuel type",
            "fuel type2",
            "engine size",
            "engine size2",
        ]
        if column in df.columns
    ]

    if specification_columns:
        group_sizes = (
            non_empty_df.groupby(
                specification_columns,
                dropna=False,
            )
            .size()
            .sort_values(ascending=False)
        )

        repeated = group_sizes[group_sizes > 1]

        print("Repeated specification groups:", len(repeated))
        print("Rows belonging to repeated groups:", repeated.sum())

        if not repeated.empty:
            print("\nTop 10 repeated groups:")
            print(repeated.head(10).to_string())
    else:
        print("No specification columns available.")

    print("\nInspection completed. No source data was modified.")


if __name__ == "__main__":
    print("\nAUTO VALUE AI - CONSOLIDATED DATA INSPECTION")

    for filename in FILES:
        inspect_dataset(filename)

    print("\n" + "=" * 75)
    print("ALL INSPECTIONS COMPLETED")
    print("=" * 75)

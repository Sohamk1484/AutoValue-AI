
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "uk"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "uk"
QUARANTINE_DIR = PROJECT_ROOT / "data" / "quarantine" / "uk"
MAX_VALID_YEAR = 2026

# Standard UK datasets only.
# Unclean datasets will be handled separately.
DATASET_FILES = [
    "audi.csv",
    "bmw.csv",
    "cclass.csv",
    "focus.csv",
    "ford.csv",
    "hyundi.csv",
    "merc.csv",
    "skoda.csv",
    "toyota.csv",
    "vauxhall.csv",
    "vw.csv",
]

BRAND_MAPPING = {
    "audi": "Audi",
    "bmw": "BMW",
    "cclass": "Mercedes-Benz",
    "focus": "Ford",
    "ford": "Ford",
    "hyundi": "Hyundai",
    "merc": "Mercedes-Benz",
    "skoda": "Skoda",
    "toyota": "Toyota",
    "vauxhall": "Vauxhall",
    "vw": "Volkswagen",
}


def clean_column_names(df):
    """Standardise column names."""
    df = df.copy()

    df.columns = [
        str(column).strip().lower()
        for column in df.columns
    ]

    column_mapping = {
        "fueltype": "fuel_type",
        "fuel type": "fuel_type",
        "enginesize": "engine_size",
        "engine size": "engine_size",
        "tax(£)": "tax",
    }

    renamed_columns = {}

    for column in df.columns:
        renamed_columns[column] = column_mapping.get(
            column,
            column.replace(" ", "_")
        )

    return df.rename(columns=renamed_columns)


def clean_price(series):
    """Remove GBP symbols and thousands separators."""
    cleaned = (
        series.astype("string")
        .str.replace("£", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )

    return pd.to_numeric(cleaned, errors="coerce")


def quarantine_invalid_years(raw_df, file_name):
    """Quarantine records with impossible future years (> MAX_VALID_YEAR) before cleaning."""
    quarantine_path = QUARANTINE_DIR / f"{Path(file_name).stem}_quarantine.csv"

    if "year" not in raw_df.columns:
        if quarantine_path.exists():
            quarantine_path.unlink()
        return raw_df.copy(), 0

    years = pd.to_numeric(raw_df["year"], errors="coerce")
    invalid_mask = years.notna() & years.gt(MAX_VALID_YEAR)
    quarantined_count = int(invalid_mask.sum())

    if quarantined_count:
        QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)
        quarantined = raw_df.loc[invalid_mask].copy()
        quarantined["source_file"] = file_name
        quarantined["source_row_index"] = quarantined.index
        quarantined["source_line_number"] = quarantined.index + 2
        quarantined["quarantine_reason"] = (
            f"year > {MAX_VALID_YEAR} (impossible future year from raw source)"
        )
        quarantined.to_csv(quarantine_path, index=False)
        print(
            f"Quarantined: {file_name} | Rows: {quarantined_count} | "
            f"Output: {quarantine_path}"
        )
    elif quarantine_path.exists():
        quarantine_path.unlink()

    return raw_df.loc[~invalid_mask].copy(), quarantined_count


def clean_dataset(file_name):
    file_path = RAW_DIR / file_name

    if not file_path.exists():
        print(f"SKIPPED: {file_name} - file not found")
        return

    raw_df = pd.read_csv(file_path)
    df, quarantined_count = quarantine_invalid_years(raw_df, file_name)

    # Standardise column names.
    df = clean_column_names(df)

    # Remove leading and trailing whitespace from text columns.
    for column in df.select_dtypes(
        include=["object", "string"]
    ).columns:
        df[column] = df[column].str.strip()

    # Clean price formatting.
    if "price" in df.columns:
        df["price"] = clean_price(df["price"])

    # Add dataset metadata.
    dataset_key = file_path.stem

    df["brand"] = BRAND_MAPPING[dataset_key]
    df["market"] = "UK"
    df["currency"] = "GBP"
    df["source_file"] = file_name

    # Save processed data without modifying raw files.
    output_path = PROCESSED_DIR / file_name

    df.to_csv(output_path, index=False)

    print(
        f"Processed: {file_name} | "
        f"Raw: {len(raw_df)} | "
        f"Processed: {len(df)} | "
        f"Quarantined: {quarantined_count} | "
        f"Columns: {len(df.columns)}"
    )


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("\nAUTO VALUE AI - UK DATA CLEANING")
    print("=" * 55)

    for file_name in DATASET_FILES:
        clean_dataset(file_name)

    print("\nCleaning run completed.")
    print(f"Output directory: {PROCESSED_DIR}")


if __name__ == "__main__":
    main()

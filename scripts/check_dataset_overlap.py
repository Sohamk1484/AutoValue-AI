
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FOLDER = PROJECT_ROOT / "data" / "raw" / "uk"

COMPARISONS = [
    ("ford.csv", "focus.csv"),
    ("merc.csv", "cclass.csv"),
]

COMPARISON_COLUMNS = [
    "model",
    "year",
    "price",
    "transmission",
    "mileage",
    "fuelType",
    "engineSize",
]


def load_dataset(filename):
    path = DATA_FOLDER / filename

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    return pd.read_csv(path)


def prepare_dataset(df):
    df = df.copy()
    df.columns = df.columns.str.strip()

    for column in df.columns:
        if df[column].dtype == "object":
            df[column] = (
                df[column]
                .astype("string")
                .str.strip()
                .str.lower()
            )

    return df


def main():
    print("\nAUTO VALUE AI - DATASET OVERLAP CHECK")
    print("=" * 55)

    for file_a, file_b in COMPARISONS:
        print(f"\nComparing {file_a} with {file_b}")

        df_a = prepare_dataset(load_dataset(file_a))
        df_b = prepare_dataset(load_dataset(file_b))

        common_columns = [
            column for column in COMPARISON_COLUMNS
            if column in df_a.columns and column in df_b.columns
        ]

        if not common_columns:
            print("No common comparison columns found.")
            continue

        missing_a = set(COMPARISON_COLUMNS) - set(df_a.columns)
        missing_b = set(COMPARISON_COLUMNS) - set(df_b.columns)

        print(f"Common columns: {common_columns}")

        if missing_a or missing_b:
            print(f"Missing in {file_a}: {sorted(missing_a)}")
            print(f"Missing in {file_b}: {sorted(missing_b)}")

        duplicates_a = df_a.duplicated(
            subset=common_columns
        ).sum()

        duplicates_b = df_b.duplicated(
            subset=common_columns
        ).sum()

        records_a = set(
            df_a[common_columns]
            .drop_duplicates()
            .itertuples(index=False, name=None)
        )

        records_b = set(
            df_b[common_columns]
            .drop_duplicates()
            .itertuples(index=False, name=None)
        )

        matching_records = records_a.intersection(records_b)

        print(f"Rows in {file_a}: {len(df_a)}")
        print(f"Rows in {file_b}: {len(df_b)}")

        print(
            f"Repeated records within {file_a}: {duplicates_a}"
        )

        print(
            f"Repeated records within {file_b}: {duplicates_b}"
        )

        print(
            f"Distinct matching records across files: "
            f"{len(matching_records)}"
        )

    print("\nOverlap investigation completed.")


if __name__ == "__main__":
    main()

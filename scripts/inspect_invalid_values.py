
from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "uk"

TARGET_FILES = [
    "unclean cclass.csv",
    "unclean focus.csv",
]

TARGET_COLUMNS = [
    "price",
    "mileage",
    "engine size",
    "engine size2",
    "mileage2",
    "fuel type",
    "fuel type2",
]


def inspect_file(file_name):
    file_path = RAW_DATA_DIR / file_name

    print("\n" + "=" * 60)
    print(f"INSPECTING: {file_name}")
    print("=" * 60)

    df = pd.read_csv(file_path)

    for column in TARGET_COLUMNS:
        if column not in df.columns:
            continue

        print(f"\nColumn: {column}")
        print(f"Data type: {df[column].dtype}")
        print(f"Missing values: {df[column].isna().sum()}")

        non_missing = df[column].dropna()

        if non_missing.empty:
            print("No non-missing values available.")
            continue

        print("Sample values:")
        print(non_missing.astype(str).head(10).to_list())

        numeric_values = pd.to_numeric(
            non_missing, errors="coerce"
        )

        invalid_values = non_missing[numeric_values.isna()]

        print(f"Non-numeric values: {len(invalid_values)}")

        if not invalid_values.empty:
            print("Examples of non-numeric values:")
            print(
                invalid_values.astype(str)
                .value_counts()
                .head(10)
                .to_dict()
            )


def main():
    print("\nAUTO VALUE AI - INVALID VALUE INVESTIGATION")

    for file_name in TARGET_FILES:
        inspect_file(file_name)

    print("\nInvestigation completed.")
    print("Original CSV files were not modified.")


if __name__ == "__main__":
    main()

from pathlib import Path
import pandas as pd


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "uk"


def load_datasets():
    """Load CSV datasets without modifying original files."""

    if not RAW_DATA_DIR.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {RAW_DATA_DIR}"
        )

    csv_files = sorted(RAW_DATA_DIR.glob("*.csv"))

    if not csv_files:
        print("No CSV files found.")
        return {}

    datasets = {}

    print("\nAUTO VALUE AI - DATASET LOADER")
    print("=" * 45)

    for file_path in csv_files:
        try:
            df = pd.read_csv(file_path)

            datasets[file_path.stem] = df

            print(f"\nLoaded: {file_path.name}")
            print(f"Rows: {len(df)}")
            print(f"Columns: {len(df.columns)}")

        except Exception as error:
            print(f"\nFailed to load: {file_path.name}")
            print(f"Reason: {error}")

    print("\n" + "=" * 45)
    print(f"Successfully loaded: {len(datasets)} / {len(csv_files)} files")

    return datasets


if __name__ == "__main__":
    load_datasets()
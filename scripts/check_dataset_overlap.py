
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FOLDER = PROJECT_ROOT / "data" / "raw" / "uk"
REPORT_FILE = PROJECT_ROOT / "docs" / "dataset_overlap_report.md"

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

    for column in df.select_dtypes(include=["object", "string"]).columns:
        df[column] = df[column].astype("string").str.strip().str.lower()

    return df


def inspect_pair(file_a, file_b):
    df_a = prepare_dataset(load_dataset(file_a))
    df_b = prepare_dataset(load_dataset(file_b))

    common_columns = [
        col for col in COMPARISON_COLUMNS
        if col in df_a.columns and col in df_b.columns
    ]

    a = df_a[common_columns].drop_duplicates()
    b = df_b[common_columns].drop_duplicates()

    matching = a.merge(b, on=common_columns, how="inner")

    only_a = a.merge(
        b, on=common_columns, how="left", indicator=True
    )
    only_a = only_a[only_a["_merge"] == "left_only"]

    only_b = b.merge(
        a, on=common_columns, how="left", indicator=True
    )
    only_b = only_b[only_b["_merge"] == "left_only"]

    return {
        "file_a": file_a,
        "file_b": file_b,
        "rows_a": len(df_a),
        "rows_b": len(df_b),
        "unique_a": len(a),
        "unique_b": len(b),
        "duplicates_a": int(df_a.duplicated(subset=common_columns).sum()),
        "duplicates_b": int(df_b.duplicated(subset=common_columns).sum()),
        "matching": len(matching),
        "only_a": len(only_a),
        "only_b": len(only_b),
    }


def main():
    report = [
        "# Dataset Overlap Investigation",
        "",
        "Comparison of overlapping UK vehicle datasets.",
        "",
        "Matching specifications do not prove identical vehicle identity.",
        "",
        "| Dataset A | Dataset B | Rows A | Rows B | Unique A | Unique B | Matching | Only A | Only B |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    ]

    print("\nAUTO VALUE AI - OVERLAP INVESTIGATION")
    print("=" * 50)

    for file_a, file_b in COMPARISONS:
        result = inspect_pair(file_a, file_b)

        report.append(
            f"| {result['file_a']} | {result['file_b']} | "
            f"{result['rows_a']} | {result['rows_b']} | "
            f"{result['unique_a']} | {result['unique_b']} | "
            f"{result['matching']} | {result['only_a']} | "
            f"{result['only_b']} |"
        )

        print(f"\n{file_a} vs {file_b}")
        for key, value in result.items():
            print(f"{key}: {value}")

    report.extend([
        "",
        "## Interpretation",
        "",
        "- Matching specifications are not confirmed duplicate vehicles.",
        "- Records unique to either dataset should be preserved.",
        "- Repeated specifications require separate investigation.",
        "- No records were deleted or modified.",
        "- A source-selection decision must be based on dataset coverage and provenance."
    ])

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text("\n".join(report), encoding="utf-8")

    print(f"\nReport saved to: {REPORT_FILE}")


if __name__ == "__main__":
    main()

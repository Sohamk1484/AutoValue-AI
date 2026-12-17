
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed" / "uk"
REPORT = ROOT / "docs" / "uk_data_quality_report.md"

FILES = [
    "audi.csv", "bmw.csv", "cclass.csv", "focus.csv",
    "ford.csv", "hyundi.csv", "merc.csv", "skoda.csv",
    "toyota.csv", "vauxhall.csv", "vw.csv"
]


def main():
    lines = [
        "# UK Dataset Quality Report",
        "",
        "Automated inspection of 11 standard UK datasets.",
        "",
        "| Dataset | Rows | Missing | Duplicates | Zero engine | Low mileage | Year > 2020 | Model whitespace |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"
    ]

    totals = {
        "rows": 0,
        "missing": 0,
        "duplicates": 0,
        "zero_engine": 0,
        "low_mileage": 0,
        "future_year": 0,
        "model_whitespace": 0
    }

    for filename in FILES:
        df = pd.read_csv(DATA_DIR / filename)

        model_whitespace = (
            df["model"].astype("string").str.strip()
            != df["model"].astype("string")
        )

        values = {
            "rows": len(df),
            "missing": int(df.isna().sum().sum()),
            "duplicates": int(df.duplicated().sum()),
            "zero_engine": int(df["engine_size"].eq(0).sum()),
            "low_mileage": int(df["mileage"].lt(1000).sum()),
            "future_year": int(df["year"].gt(2020).sum()),
            "model_whitespace": int(model_whitespace.sum())
        }

        for key, value in values.items():
            totals[key] += value

        lines.append(
            f"| {filename} | {values['rows']} | "
            f"{values['missing']} | {values['duplicates']} | "
            f"{values['zero_engine']} | {values['low_mileage']} | "
            f"{values['future_year']} | {values['model_whitespace']} |"
        )

    lines.extend([
        "",
        "## Overall Summary",
        ""
    ])

    for key, value in totals.items():
        lines.append(f"- {key.replace('_', ' ').title()}: {value}")

    lines.extend([
        "",
        "## Investigation Notes",
        "",
        "- Low mileage means below 1,000; these records are not automatically invalid.",
        "- Zero engine sizes require fuel-type and vehicle-variant review.",
        "- Years above 2020 are flagged for investigation, not automatically corrected.",
        "- Exact duplicate rows are reported, not automatically deleted.",
        "- Model whitespace is reported for standardisation.",
        "- Original raw datasets remain unchanged."
    ])

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")

    print("UK DATA QUALITY REPORT GENERATED")
    print("=" * 40)

    for key, value in totals.items():
        print(f"{key}: {value}")

    print(f"\nReport: {REPORT}")


if __name__ == "__main__":
    main()

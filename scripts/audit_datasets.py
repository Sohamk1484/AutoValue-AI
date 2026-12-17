
import csv
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FOLDER = PROJECT_ROOT / "data" / "raw" / "uk"
REPORT_FOLDER = PROJECT_ROOT / "docs"
REPORT_FILE = REPORT_FOLDER / "dataset_audit.md"

def read_csv(file_path):
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            with open(file_path, "r", encoding=encoding, newline="") as file:
                return list(csv.reader(file))
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not decode {file_path.name}")

def audit_file(file_path):
    rows = read_csv(file_path)

    if not rows:
        return {"name": file_path.name, "error": "Empty file"}

    headers = [h.strip() for h in rows[0]]
    data = rows[1:]
    column_count = len(headers)

    missing = Counter()
    duplicate_rows = 0
    seen = set()

    for row in data:
        normalized = tuple(value.strip() for value in row)

        if normalized in seen:
            duplicate_rows += 1
        else:
            seen.add(normalized)

        for index, header in enumerate(headers):
            value = row[index].strip() if index < len(row) else ""
            if not value:
                missing[header] += 1

    price_columns = [
        header for header in headers
        if "price" in header.lower()
    ]

    price_summary = {}

    for price_column in price_columns:
        index = headers.index(price_column)
        values = []

        for row in data:
            if index >= len(row):
                continue

            raw_value = row[index].strip()
            cleaned = "".join(
                char for char in raw_value
                if char.isdigit() or char in ".-"
            )

            try:
                values.append(float(cleaned))
            except ValueError:
                pass

        if values:
            price_summary[price_column] = {
                "valid": len(values),
                "minimum": min(values),
                "maximum": max(values)
            }

    return {
        "name": file_path.name,
        "records": len(data),
        "columns": column_count,
        "headers": headers,
        "missing": dict(missing),
        "duplicates": duplicate_rows,
        "price_summary": price_summary
    }

def main():
    REPORT_FOLDER.mkdir(parents=True, exist_ok=True)

    files = sorted(DATA_FOLDER.glob("*.csv"))

    if not files:
        print(f"No CSV files found in: {DATA_FOLDER}")
        return

    results = [audit_file(file) for file in files]

    report = [
        "# UK Used-Car Dataset Audit",
        "",
        f"Total CSV files inspected: {len(files)}",
        ""
    ]

    for result in results:
        report.extend([
            f"## {result['name']}",
            ""
        ])

        if "error" in result:
            report.extend([result["error"], ""])
            continue

        report.extend([
            f"- Records: {result['records']}",
            f"- Columns: {result['columns']}",
            f"- Duplicate rows: {result['duplicates']}",
            f"- Headers: {', '.join(result['headers'])}",
            "- Missing values:"
        ])

        if result["missing"]:
            for column, count in result["missing"].items():
                report.append(f"  - {column}: {count}")
        else:
            report.append("  - None detected")

        report.append("- Price summary:")

        if result["price_summary"]:
            for column, summary in result["price_summary"].items():
                report.append(
                    f"  - {column}: {summary['valid']} valid values, "
                    f"minimum {summary['minimum']}, "
                    f"maximum {summary['maximum']}"
                )
        else:
            report.append("  - No price column detected")

        report.append("")

    REPORT_FILE.write_text("\n".join(report), encoding="utf-8")

    print("Dataset audit completed.")
    print(f"CSV files inspected: {len(files)}")
    print(f"Report saved to: {REPORT_FILE}")

if __name__ == "__main__":
    main()

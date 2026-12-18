
"""Audit raw UK used-car CSV datasets without modifying source data."""

import csv
import re
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FOLDER = PROJECT_ROOT / "data" / "raw" / "uk"
REPORT_FOLDER = PROJECT_ROOT / "docs"
REPORT_FILE = REPORT_FOLDER / "dataset_audit.md"

PRICE_PATTERN = re.compile(
    r"^[£$€]?\s*-?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?$"
)


def read_csv(file_path):
    """Read a CSV using UTF-8 BOM support and a Windows encoding fallback."""

    for encoding in ("utf-8-sig", "cp1252"):
        try:
            with open(
                file_path,
                "r",
                encoding=encoding,
                newline="",
            ) as file:
                return list(csv.reader(file, strict=True))

        except UnicodeDecodeError:
            continue

    raise ValueError(f"Could not decode {file_path.name}")


def parse_price(raw_value):
    """Parse a strictly formatted price, returning None if invalid."""

    value = raw_value.strip()

    if not value or not PRICE_PATTERN.fullmatch(value):
        return None

    cleaned = value.replace("£", "").replace("$", "").replace("€", "")
    cleaned = cleaned.replace(",", "").strip()

    try:
        return float(cleaned)
    except ValueError:
        return None


def audit_file(file_path):
    """Inspect one CSV file without changing its contents."""

    try:
        rows = read_csv(file_path)
    except (OSError, csv.Error, ValueError) as error:
        return {
            "name": file_path.name,
            "error": str(error),
        }

    if not rows:
        return {
            "name": file_path.name,
            "error": "Empty file",
        }

    headers = [header.strip() for header in rows[0]]
    data = rows[1:]

    column_count = len(headers)
    missing = Counter()
    duplicate_rows = 0
    malformed_rows = 0
    seen = set()

    for row in data:
        normalized = tuple(value.strip() for value in row)

        if normalized in seen:
            duplicate_rows += 1
        else:
            seen.add(normalized)

        if len(row) != column_count:
            malformed_rows += 1

        for index, header in enumerate(headers):
            value = row[index].strip() if index < len(row) else ""

            if not value:
                missing[header] += 1

    price_columns = [
        (index, header)
        for index, header in enumerate(headers)
        if "price" in header.lower()
    ]

    price_summary = {}

    for index, price_column in price_columns:
        values = []
        invalid_prices = 0

        for row in data:
            if index >= len(row):
                continue

            raw_value = row[index].strip()

            # Empty values are already accounted for as missing values.
            if not raw_value:
                continue

            parsed_value = parse_price(raw_value)

            if parsed_value is None:
                invalid_prices += 1
            else:
                values.append(parsed_value)

        price_summary[price_column] = {
            "valid": len(values),
            "invalid": invalid_prices,
            "minimum": min(values) if values else None,
            "maximum": max(values) if values else None,
        }

    return {
        "name": file_path.name,
        "records": len(data),
        "columns": column_count,
        "headers": headers,
        "missing": dict(missing),
        "duplicates": duplicate_rows,
        "malformed_rows": malformed_rows,
        "price_summary": price_summary,
    }


def build_report(results, total_files):
    """Build the Markdown report from audit results."""

    report = [
        "# UK Used-Car Dataset Audit",
        "",
        f"Total CSV files inspected: {total_files}",
        "",
    ]

    for result in results:
        report.extend([
            f"## {result['name']}",
            "",
        ])

        if "error" in result:
            report.extend([
                f"Audit error: {result['error']}",
                "",
            ])
            continue

        report.extend([
            f"- Records: {result['records']}",
            f"- Columns: {result['columns']}",
            f"- Duplicate rows: {result['duplicates']}",
            f"- Malformed rows: {result['malformed_rows']}",
            f"- Headers: {', '.join(result['headers'])}",
            "- Missing values:",
        ])

        if result["missing"]:
            for column, count in result["missing"].items():
                report.append(f"  - {column}: {count}")
        else:
            report.append("  - None detected")

        report.append("- Price summary:")

        if result["price_summary"]:
            for column, summary in result["price_summary"].items():
                minimum = summary["minimum"]
                maximum = summary["maximum"]

                if minimum is None:
                    range_text = "no valid values"
                else:
                    range_text = (
                        f"minimum {minimum}, maximum {maximum}"
                    )

                report.append(
                    f"  - {column}: {summary['valid']} valid values, "
                    f"{summary['invalid']} invalid values, "
                    f"{range_text}"
                )
        else:
            report.append("  - No price column detected")

        report.append("")

    return "\n".join(report)


def main():
    """Run the raw UK dataset audit and save its report."""

    REPORT_FOLDER.mkdir(parents=True, exist_ok=True)

    files = sorted(DATA_FOLDER.glob("*.csv"))

    if not files:
        print(f"No CSV files found in: {DATA_FOLDER}")
        return

    results = [audit_file(file) for file in files]

    report = build_report(results, len(files))

    REPORT_FILE.write_text(report, encoding="utf-8")

    successful = sum("error" not in result for result in results)
    failed = len(results) - successful

    print("Dataset audit completed.")
    print(f"CSV files inspected: {len(files)}")
    print(f"Successfully audited: {successful}")
    print(f"Files with audit errors: {failed}")
    print(f"Report saved to: {REPORT_FILE}")


if __name__ == "__main__":
    main()

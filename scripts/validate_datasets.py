"""Consolidated validation and data-quality reporting for processed UK datasets."""

from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / "uk"
DATA_DIR = ROOT / "data" / "processed" / "uk"
QUARANTINE_DIR = ROOT / "data" / "quarantine" / "uk"
VALIDATION_REPORT = ROOT / "docs" / "validation_report.md"
QUALITY_REPORT = ROOT / "docs" / "uk_data_quality_report.md"

FILES = [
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

EXPECTED_BRANDS = {
    "audi.csv": "Audi",
    "bmw.csv": "BMW",
    "cclass.csv": "Mercedes-Benz",
    "focus.csv": "Ford",
    "ford.csv": "Ford",
    "hyundi.csv": "Hyundai",
    "merc.csv": "Mercedes-Benz",
    "skoda.csv": "Skoda",
    "toyota.csv": "Toyota",
    "vauxhall.csv": "Vauxhall",
    "vw.csv": "Volkswagen",
}

REQUIRED_COLUMNS = [
    "model",
    "year",
    "price",
    "transmission",
    "mileage",
    "fuel_type",
    "engine_size",
    "brand",
    "market",
    "currency",
    "source_file",
]

OPTIONAL_COLUMNS = ["tax", "mpg"]
ALLOWED_COLUMNS = set(REQUIRED_COLUMNS) | set(OPTIONAL_COLUMNS)

REQUIRED_NUMERIC_COLUMNS = ["year", "price", "mileage", "engine_size"]
OPTIONAL_NUMERIC_COLUMNS = ["tax", "mpg"]

QUARANTINE_TRACEABILITY_COLUMNS = [
    "source_file",
    "source_row_index",
    "source_line_number",
    "quarantine_reason",
]

# Observed source categories across the standard UK datasets.
ALLOWED_TRANSMISSIONS = {"Automatic", "Manual", "Other", "Semi-Auto"}
ALLOWED_FUEL_TYPES = {"Diesel", "Electric", "Hybrid", "Other", "Petrol"}

# Validation and review thresholds with documented rationale:
# - Years > 2026 exceed the current calendar year (error).
# - Years in 2021-2026 exceed the ~2020 UK collection era (warning).
# - Years < 1995 fall outside mainstream 1995-2020 stock (warning, not error).
CURRENT_MAX_YEAR = 2026
DATASET_ERA_MAX_YEAR = 2020
OLD_YEAR_THRESHOLD = 1995

# - Mileage < 1,000 may reflect delivery-mileage vehicles; > 200,000 is rare fleet wear.
LOW_MILEAGE_THRESHOLD = 1000
HIGH_MILEAGE_THRESHOLD = 200000

# - Prices < GBP 500 or >= GBP 100,000 may reflect budget/luxury vehicles or placeholders.
LOW_PRICE_THRESHOLD = 500
HIGH_PRICE_THRESHOLD = 100000

# - Observed valid non-zero engines start at 0.6L (BMW i3 range-extender) and reach 6.6L;
#   < 0.8L or > 6.0L surfaces unusual variants or cc-scale mistakes for review.
LOW_ENGINE_SIZE_THRESHOLD = 0.8
HIGH_ENGINE_SIZE_THRESHOLD = 6.0

# - UK VED road tax in observed files spans GBP 0-580; > 600 is flagged for review.
MAX_TAX_THRESHOLD = 600

# - MPG < 10 or > 200 captures extreme/WLTP hybrid-electric figures for review.
LOW_MPG_THRESHOLD = 10.0
HIGH_MPG_THRESHOLD = 200.0


def is_text_series(series):
    """Return True for object or pandas string dtypes (pandas 2.x and 3.x safe)."""
    return (
        pd.api.types.is_string_dtype(series.dtype)
        or pd.api.types.is_object_dtype(series.dtype)
    )


def count_blank_strings(series):
    """Count non-null entries that are empty or whitespace-only."""
    if not is_text_series(series):
        return 0
    non_null = series.dropna().astype("string")
    return int(non_null.str.strip().eq("").sum())


def count_edge_whitespace(series):
    """Count non-null, non-empty strings with leading or trailing whitespace."""
    if not is_text_series(series):
        return 0
    non_null = series.dropna().astype("string")
    non_empty = non_null[non_null.str.strip().ne("")]
    return int(non_empty.ne(non_empty.str.strip()).sum())


def check_numeric_column(df, col, *, allow_zero=True, require_integer=False):
    """Validate numeric conversion, sign, zero, and integrality for a column."""
    errors = []
    values = pd.to_numeric(df[col], errors="coerce")

    non_numeric = int((df[col].notna() & values.isna()).sum())
    if non_numeric:
        errors.append(f"{col}: {non_numeric} non-numeric value(s)")

    negative = int((values.notna() & values.lt(0)).sum())
    if negative:
        errors.append(f"{col}: {negative} negative value(s)")

    if not allow_zero:
        zero_count = int((values.notna() & values.eq(0)).sum())
        if zero_count:
            errors.append(f"{col}: {zero_count} zero value(s)")

    if require_integer:
        fractional = int((values.notna() & values.mod(1).ne(0)).sum())
        if fractional:
            errors.append(f"{col}: {fractional} fractional value(s)")

    return values, errors


def check_allowed_categories(df, col, allowed_values):
    """Check that all non-blank entries belong to the allowed category set."""
    series = df[col].dropna().astype("string").str.strip()
    non_blank = series[series.ne("")]
    invalid_values = sorted(set(non_blank[~non_blank.isin(allowed_values)].tolist()))
    if not invalid_values:
        return None
    invalid_count = int((~non_blank.isin(allowed_values)).sum())
    preview = ", ".join(invalid_values[:5])
    suffix = "..." if len(invalid_values) > 5 else ""
    return f"{col}: {invalid_count} unexpected category value(s) ({preview}{suffix})"


def check_metadata(df, filename):
    """Validate brand, market, currency, and source_file metadata columns."""
    errors = []
    expected_brand = EXPECTED_BRANDS.get(filename)

    checks = [
        ("market", "UK"),
        ("currency", "GBP"),
        ("source_file", filename),
    ]
    if expected_brand is not None:
        checks.insert(0, ("brand", expected_brand))

    for col, expected in checks:
        series = df[col].fillna("").astype("string").str.strip()
        mismatch = int(series.ne(expected).sum())
        if mismatch:
            errors.append(
                f"{col}: {mismatch} value(s) did not match expected '{expected}'"
            )

    return errors


def inspect_quarantine(filename):
    """Validate quarantined records and traceability metadata for a dataset."""
    quarantine_path = QUARANTINE_DIR / f"{Path(filename).stem}_quarantine.csv"
    if not quarantine_path.exists():
        return 0, [], []

    try:
        q_df = pd.read_csv(quarantine_path)
    except Exception as error:
        return 0, [f"quarantine: failed to read {quarantine_path.name} ({error})"], []

    errors = []
    if q_df.empty:
        errors.append(f"quarantine: {quarantine_path.name} contains 0 rows")
        return 0, errors, []

    missing_trace = [
        col for col in QUARANTINE_TRACEABILITY_COLUMNS if col not in q_df.columns
    ]
    if missing_trace:
        errors.append(
            f"quarantine: missing traceability column(s) {missing_trace}"
        )
        return len(q_df), errors, []

    for col in QUARANTINE_TRACEABILITY_COLUMNS:
        missing = int(q_df[col].isna().sum()) + count_blank_strings(q_df[col])
        if missing:
            errors.append(
                f"quarantine: {col} has {missing} missing or blank value(s)"
            )

    source_files = q_df["source_file"].fillna("").astype("string").str.strip()
    bad_source = int(source_files.ne(filename).sum())
    if bad_source:
        errors.append(
            f"quarantine: {bad_source} row(s) with unexpected source_file"
        )

    row_idx = pd.to_numeric(q_df["source_row_index"], errors="coerce")
    line_num = pd.to_numeric(q_df["source_line_number"], errors="coerce")
    invalid_idx = int((row_idx.isna() | row_idx.lt(0) | row_idx.mod(1).ne(0)).sum())
    if invalid_idx:
        errors.append(
            f"quarantine: {invalid_idx} invalid source_row_index value(s)"
        )

    invalid_line = int(
        (line_num.isna() | line_num.ne(row_idx + 2)).sum()
    )
    if invalid_line:
        errors.append(
            f"quarantine: {invalid_line} inconsistent source_line_number value(s)"
        )

    dup_idx = int(row_idx.dropna().duplicated().sum())
    if dup_idx:
        errors.append(
            f"quarantine: {dup_idx} duplicate quarantined source_row_index entry/entries"
        )

    records = []
    for _, row in q_df.iterrows():
        records.append({
            "source_file": str(row.get("source_file", "")),
            "source_row_index": row.get("source_row_index", ""),
            "source_line_number": row.get("source_line_number", ""),
            "quarantine_reason": str(row.get("quarantine_reason", "")),
            "model": str(row.get("model", "")).strip(),
            "year": row.get("year", ""),
            "price": row.get("price", ""),
        })

    return len(q_df), errors, records


def check_raw_reconciliation(filename, processed_rows, quarantined_rows):
    """Verify raw row count equals processed plus quarantined row counts."""
    raw_path = RAW_DIR / filename
    if not raw_path.exists():
        return None, f"raw reconciliation: missing raw file {raw_path.name}"

    try:
        raw_df = pd.read_csv(raw_path)
    except Exception as error:
        return None, f"raw reconciliation: could not read {raw_path.name} ({error})"

    raw_rows = len(raw_df)
    if raw_rows != processed_rows + quarantined_rows:
        return raw_rows, (
            f"raw reconciliation: row count mismatch "
            f"(raw={raw_rows}, processed={processed_rows}, quarantined={quarantined_rows})"
        )

    return raw_rows, None


def collect_warnings(df, numeric, present_optional, whitespace_counts):
    """Collect non-blocking data-quality warnings and review flags."""
    warnings = []

    for col, count in whitespace_counts.items():
        if count:
            warnings.append(
                f"{col}: {count} value(s) with leading/trailing whitespace"
            )

    duplicates = int(df.duplicated().sum())
    if duplicates:
        warnings.append(f"duplicates: {duplicates} exact duplicate row(s)")

    years = numeric["year"]
    old_years = int((years.notna() & years.lt(OLD_YEAR_THRESHOLD)).sum())
    if old_years:
        warnings.append(
            f"year: {old_years} vehicle(s) before {OLD_YEAR_THRESHOLD}"
        )

    post_2020_years = int(
        (
            years.notna()
            & years.gt(DATASET_ERA_MAX_YEAR)
            & years.le(CURRENT_MAX_YEAR)
        ).sum()
    )
    if post_2020_years:
        warnings.append(
            f"year: {post_2020_years} vehicle(s) between "
            f"{DATASET_ERA_MAX_YEAR + 1} and {CURRENT_MAX_YEAR}"
        )

    mileage = numeric["mileage"]
    low_mileage = int((mileage.notna() & mileage.lt(LOW_MILEAGE_THRESHOLD)).sum())
    if low_mileage:
        warnings.append(
            f"mileage: {low_mileage} value(s) below {LOW_MILEAGE_THRESHOLD:,}"
        )

    extreme_mileage = int(
        (mileage.notna() & mileage.gt(HIGH_MILEAGE_THRESHOLD)).sum()
    )
    if extreme_mileage:
        warnings.append(
            f"mileage: {extreme_mileage} extreme value(s) above {HIGH_MILEAGE_THRESHOLD:,}"
        )

    price = numeric["price"]
    low_price = int((price.notna() & price.gt(0) & price.lt(LOW_PRICE_THRESHOLD)).sum())
    if low_price:
        warnings.append(
            f"price: {low_price} unusually low value(s) below GBP {LOW_PRICE_THRESHOLD}"
        )

    high_price = int((price.notna() & price.ge(HIGH_PRICE_THRESHOLD)).sum())
    if high_price:
        warnings.append(
            f"price: {high_price} high value(s) at or above GBP {HIGH_PRICE_THRESHOLD:,}"
        )

    engine = numeric["engine_size"]
    zero_engine_mask = engine.notna() & engine.eq(0)
    zero_engine = int(zero_engine_mask.sum())
    zero_by_fuel = {}
    if zero_engine:
        fuel_series = (
            df.loc[zero_engine_mask, "fuel_type"]
            .fillna("Missing")
            .astype("string")
            .str.strip()
        )
        zero_by_fuel = {
            str(fuel): int(count)
            for fuel, count in fuel_series.value_counts().items()
        }
        breakdown = ", ".join(
            f"{fuel}: {count}" for fuel, count in sorted(zero_by_fuel.items())
        )
        warnings.append(
            f"engine_size: {zero_engine} zero value(s) ({breakdown})"
        )

    unusual_low_engine = int(
        (engine.notna() & engine.gt(0) & engine.lt(LOW_ENGINE_SIZE_THRESHOLD)).sum()
    )
    if unusual_low_engine:
        warnings.append(
            f"engine_size: {unusual_low_engine} non-zero value(s) below "
            f"{LOW_ENGINE_SIZE_THRESHOLD}L"
        )

    unusual_high_engine = int(
        (engine.notna() & engine.gt(HIGH_ENGINE_SIZE_THRESHOLD)).sum()
    )
    if unusual_high_engine:
        warnings.append(
            f"engine_size: {unusual_high_engine} value(s) above "
            f"{HIGH_ENGINE_SIZE_THRESHOLD}L"
        )

    if "tax" in present_optional:
        tax = numeric["tax"]
        high_tax = int((tax.notna() & tax.gt(MAX_TAX_THRESHOLD)).sum())
        if high_tax:
            warnings.append(
                f"tax: {high_tax} value(s) above GBP {MAX_TAX_THRESHOLD}"
            )

    if "mpg" in present_optional:
        mpg = numeric["mpg"]
        low_mpg = int((mpg.notna() & mpg.ge(0) & mpg.lt(LOW_MPG_THRESHOLD)).sum())
        if low_mpg:
            warnings.append(
                f"mpg: {low_mpg} unusually low value(s) below {LOW_MPG_THRESHOLD:g}"
            )
        high_mpg = int((mpg.notna() & mpg.gt(HIGH_MPG_THRESHOLD)).sum())
        if high_mpg:
            warnings.append(
                f"mpg: {high_mpg} extreme value(s) above {HIGH_MPG_THRESHOLD:g}"
            )

    return warnings, {
        "duplicates": duplicates,
        "zero_engine": zero_engine,
        "zero_by_fuel": zero_by_fuel,
        "low_mileage": low_mileage,
    }


def validate_dataset(filename):
    """Validate one processed UK CSV file and return structured metrics and findings."""
    quarantined_rows, quarantine_errors, quarantine_records = inspect_quarantine(
        filename
    )

    path = DATA_DIR / filename
    if not path.exists():
        return {
            "filename": filename,
            "status": "FAIL",
            "raw_rows": None,
            "rows": 0,
            "quarantined_rows": quarantined_rows,
            "quarantine_records": quarantine_records,
            "errors": [f"Processed file not found: {path}", *quarantine_errors],
            "warnings": [],
            "metrics": None,
        }

    try:
        df = pd.read_csv(path)
    except Exception as error:
        return {
            "filename": filename,
            "status": "FAIL",
            "raw_rows": None,
            "rows": 0,
            "quarantined_rows": quarantined_rows,
            "quarantine_records": quarantine_records,
            "errors": [f"Failed to read CSV: {error}", *quarantine_errors],
            "warnings": [],
            "metrics": None,
        }

    rows = len(df)
    errors = [*quarantine_errors]

    raw_rows, raw_error = check_raw_reconciliation(
        filename, rows, quarantined_rows
    )
    if raw_error:
        errors.append(raw_error)

    missing_required = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    unexpected_columns = sorted(col for col in df.columns if col not in ALLOWED_COLUMNS)
    present_optional = [col for col in OPTIONAL_COLUMNS if col in df.columns]
    missing_optional = [col for col in OPTIONAL_COLUMNS if col not in df.columns]

    if unexpected_columns:
        errors.append(f"Unexpected column(s): {unexpected_columns}")

    if missing_required:
        errors.append(f"Missing required column(s): {missing_required}")
        return {
            "filename": filename,
            "status": "FAIL",
            "raw_rows": raw_rows,
            "rows": rows,
            "quarantined_rows": quarantined_rows,
            "quarantine_records": quarantine_records,
            "errors": errors,
            "warnings": [],
            "metrics": None,
        }

    # Check missing and blank required values, plus whitespace in text columns.
    total_missing_cells = 0
    whitespace_counts = {}
    for col in df.columns:
        null_count = int(df[col].isna().sum())
        blank_count = count_blank_strings(df[col])
        total_missing_cells += null_count + blank_count

        if col in REQUIRED_COLUMNS and (null_count + blank_count):
            errors.append(
                f"{col}: {null_count + blank_count} missing or blank value(s)"
            )

        ws_count = count_edge_whitespace(df[col])
        if ws_count:
            whitespace_counts[col] = ws_count

    # Validate required and present optional numeric columns.
    numeric = {}
    numeric_specs = {
        "year": {"allow_zero": False, "require_integer": True},
        "price": {"allow_zero": False, "require_integer": False},
        "mileage": {"allow_zero": True, "require_integer": False},
        "engine_size": {"allow_zero": True, "require_integer": False},
    }
    for col in OPTIONAL_NUMERIC_COLUMNS:
        if col in present_optional:
            numeric_specs[col] = {"allow_zero": True, "require_integer": False}

    for col, spec in numeric_specs.items():
        values, col_errors = check_numeric_column(df, col, **spec)
        numeric[col] = values
        errors.extend(col_errors)

    future_years = int(
        (numeric["year"].notna() & numeric["year"].gt(CURRENT_MAX_YEAR)).sum()
    )
    if future_years:
        errors.append(
            f"year: {future_years} impossible future value(s) above {CURRENT_MAX_YEAR}"
        )

    for col, allowed in (
        ("transmission", ALLOWED_TRANSMISSIONS),
        ("fuel_type", ALLOWED_FUEL_TYPES),
    ):
        cat_error = check_allowed_categories(df, col, allowed)
        if cat_error:
            errors.append(cat_error)

    errors.extend(check_metadata(df, filename))

    warnings, warning_metrics = collect_warnings(
        df, numeric, present_optional, whitespace_counts
    )
    if missing_optional:
        warnings.append(
            f"optional columns absent (allowed by schema): {', '.join(missing_optional)}"
        )

    year_gt_2020 = int(
        (numeric["year"].notna() & numeric["year"].gt(DATASET_ERA_MAX_YEAR)).sum()
    )

    if errors:
        status = "FAIL"
    elif warnings:
        status = "PASS WITH WARNINGS"
    else:
        status = "PASS"

    return {
        "filename": filename,
        "status": status,
        "raw_rows": raw_rows,
        "rows": rows,
        "quarantined_rows": quarantined_rows,
        "quarantine_records": quarantine_records,
        "errors": errors,
        "warnings": warnings,
        "metrics": {
            "rows": rows,
            "raw_rows": raw_rows if raw_rows is not None else 0,
            "quarantined_rows": quarantined_rows,
            "missing": total_missing_cells,
            "duplicates": warning_metrics["duplicates"],
            "zero_engine": warning_metrics["zero_engine"],
            "zero_by_fuel": warning_metrics["zero_by_fuel"],
            "low_mileage": warning_metrics["low_mileage"],
            "year_gt_2020": year_gt_2020,
            "model_whitespace": whitespace_counts.get("model", 0),
        },
    }


def build_validation_report(results, extra_errors=None):
    """Render docs/validation_report.md with clean tables and separated sections."""
    extra_errors = extra_errors or []
    total_files = len(results)
    total_raw_rows = sum(r["raw_rows"] or 0 for r in results)
    total_rows = sum(r["rows"] for r in results)
    total_quarantined = sum(r["quarantined_rows"] for r in results)
    total_errors = sum(len(r["errors"]) for r in results) + len(extra_errors)
    total_warnings = sum(len(r["warnings"]) for r in results)
    outcome = "FAILED (validation errors detected)" if total_errors else "PASSED"

    lines = [
        "# UK Processed Dataset Validation Report",
        "",
        "Consolidated validation of the 11 standard processed UK vehicle datasets against raw source files, quarantined records, and the canonical UK schema.",
        "",
        "## Dataset Summary",
        "",
        "| Dataset | Status | Raw Rows | Processed Rows | Quarantined Rows | Errors | Warnings |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    for result in results:
        raw_display = result["raw_rows"] if result["raw_rows"] is not None else "N/A"
        lines.append(
            f"| {result['filename']} | {result['status']} | "
            f"{raw_display} | {result['rows']} | {result['quarantined_rows']} | "
            f"{len(result['errors'])} | {len(result['warnings'])} |"
        )

    lines.extend(["", "## Validation Errors", ""])
    error_lines = [
        f"- **{result['filename']}:** {error}"
        for result in results
        for error in result["errors"]
    ]
    error_lines.extend(f"- **Quarantine directory:** {err}" for err in extra_errors)
    if error_lines:
        lines.extend(error_lines)
    else:
        lines.append("- No validation errors detected.")

    lines.extend(["", "## Quarantined Records", ""])
    quarantine_lines = [
        record
        for result in results
        for record in result["quarantine_records"]
    ]
    if quarantine_lines:
        lines.extend([
            "| Source File | Source Row Index | Source Line Number | Model | Year | Price | Quarantine Reason |",
            "|---|---:|---:|---|---:|---:|---|",
        ])
        for rec in quarantine_lines:
            lines.append(
                f"| {rec['source_file']} | {rec['source_row_index']} | "
                f"{rec['source_line_number']} | {rec['model']} | "
                f"{rec['year']} | {rec['price']} | {rec['quarantine_reason']} |"
            )
    else:
        lines.append("- No records quarantined.")

    lines.extend(["", "## Warnings and Review Flags", ""])
    warning_lines = [
        f"- **{result['filename']}:** {warning}"
        for result in results
        for warning in result["warnings"]
    ]
    if warning_lines:
        lines.extend(warning_lines)
    else:
        lines.append("- No review warnings detected.")

    lines.extend([
        "",
        "## Threshold Rationale",
        "",
        "| Check | Rule / Threshold | Classification | Rationale |",
        "|---|---|---|---|",
        f"| Future years | `year > {CURRENT_MAX_YEAR}` | Error | Exceeds current calendar year ({CURRENT_MAX_YEAR}); quarantined during cleaning rather than guessed or silently deleted. |",
        f"| Post-collection years | `{DATASET_ERA_MAX_YEAR} < year <= {CURRENT_MAX_YEAR}` | Warning | UK source collection ends at {DATASET_ERA_MAX_YEAR}. |",
        f"| Old vehicle years | `year < {OLD_YEAR_THRESHOLD}` | Warning | Flags rare classic or placeholder years (e.g., 1970) for review without rejecting them. |",
        f"| Low mileage | `mileage < {LOW_MILEAGE_THRESHOLD:,}` | Warning | May represent delivery-mileage or nearly-new vehicles. |",
        f"| Extreme mileage | `mileage > {HIGH_MILEAGE_THRESHOLD:,}` | Warning | Rare high-mileage outliers flagged for review. |",
        f"| Unusual prices | `0 < price < {LOW_PRICE_THRESHOLD}` or `price >= {HIGH_PRICE_THRESHOLD:,}` | Warning | Surfacing budget outliers, luxury vehicles, and potential placeholder prices without rejecting valid cars. |",
        "| Zero engine sizes | `engine_size == 0` | Warning | Broken down by `fuel_type`; Petrol/Diesel require variant review while Electric may be legitimate. |",
        f"| Unusual engine sizes | `0 < engine_size < {LOW_ENGINE_SIZE_THRESHOLD}` or `engine_size > {HIGH_ENGINE_SIZE_THRESHOLD}` | Warning | Covers rare small range-extenders (0.6L), large V8/V12 models (up to 6.6L), and cc-scale errors. |",
        f"| High road tax | `tax > {MAX_TAX_THRESHOLD}` | Warning | Observed UK VED spans GBP 0-580; GBP 0 tax is valid for low-emission cars. |",
        f"| Extreme MPG | `mpg < {LOW_MPG_THRESHOLD:g}` or `mpg > {HIGH_MPG_THRESHOLD:g}` | Warning | Flags implausibly low values and high Hybrid/Electric WLTP figures. |",
        "| Exact duplicates | Identical processed rows | Warning | Reported for awareness; matching specs are not deleted without vehicle IDs. |",
        "",
        "## Summary",
        "",
        f"- Files inspected: {total_files}",
        f"- Total raw rows: {total_raw_rows}",
        f"- Total processed ML-ready rows: {total_rows}",
        f"- Total quarantined rows: {total_quarantined}",
        f"- Row-count reconciliation (`processed + quarantined == raw`): {total_rows} + {total_quarantined} = {total_rows + total_quarantined} (raw: {total_raw_rows})",
        f"- Total validation errors: {total_errors}",
        f"- Total warning/review entries: {total_warnings}",
        f"- Validation outcome: {outcome}",
        "",
        "Review warnings are not automatic rejection rules.",
        "Quarantined records are excluded from ML-ready processed datasets and preserved separately for traceability.",
        "",
    ])

    return "\n".join(lines)


def build_quality_report(results):
    """Render docs/uk_data_quality_report.md preserving existing metrics and notes."""
    lines = [
        "# UK Dataset Quality Report",
        "",
        "Automated inspection of 11 standard UK datasets.",
        "",
        "| Dataset | Rows | Raw Rows | Quarantined | Missing | Duplicates | Zero engine | Low mileage | Year > 2020 | Model whitespace |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    totals = {
        "rows": 0,
        "raw_rows": 0,
        "quarantined_rows": 0,
        "missing": 0,
        "duplicates": 0,
        "zero_engine": 0,
        "low_mileage": 0,
        "year_gt_2020": 0,
        "model_whitespace": 0,
    }
    overall_zero_by_fuel = {}

    for result in results:
        metrics = result["metrics"]
        if metrics is None:
            lines.append(
                f"| {result['filename']} | 0 | 0 | {result['quarantined_rows']} | N/A | N/A | N/A | N/A | N/A | N/A |"
            )
            continue

        for key in totals:
            totals[key] += metrics[key]

        for fuel, count in metrics["zero_by_fuel"].items():
            overall_zero_by_fuel[fuel] = overall_zero_by_fuel.get(fuel, 0) + count

        lines.append(
            f"| {result['filename']} | {metrics['rows']} | "
            f"{metrics['raw_rows']} | {metrics['quarantined_rows']} | "
            f"{metrics['missing']} | {metrics['duplicates']} | "
            f"{metrics['zero_engine']} | {metrics['low_mileage']} | "
            f"{metrics['year_gt_2020']} | {metrics['model_whitespace']} |"
        )

    lines.extend(["", "## Overall Summary", ""])
    summary_labels = {
        "rows": "Processed ML-Ready Rows",
        "raw_rows": "Raw Rows",
        "quarantined_rows": "Quarantined Rows",
        "missing": "Missing",
        "duplicates": "Duplicates",
        "zero_engine": "Zero Engine",
        "low_mileage": "Low Mileage",
        "year_gt_2020": "Future Year (> 2020)",
        "model_whitespace": "Model Whitespace",
    }
    for key, label in summary_labels.items():
        lines.append(f"- {label}: {totals[key]}")

    lines.extend(["", "## Zero Engine-Size Breakdown by Fuel Type", ""])
    if overall_zero_by_fuel:
        for fuel, count in sorted(overall_zero_by_fuel.items()):
            lines.append(f"- {fuel}: {count}")
    else:
        lines.append("- None detected")

    lines.extend([
        "",
        "## Investigation Notes",
        "",
        "- Low mileage means below 1,000; these records are not automatically invalid.",
        "- Zero engine sizes require fuel-type and vehicle-variant review.",
        "- Impossible future years (> 2026) are quarantined into `data/quarantine/uk/` rather than guessed or silently deleted.",
        "- Raw row counts reconcile with processed plus quarantined row counts (`raw = processed + quarantined`).",
        "- Exact duplicate rows are reported, not automatically deleted.",
        "- Model whitespace is reported for standardisation.",
        "- Original raw datasets remain unchanged.",
        "",
    ])

    return "\n".join(lines)


def main():
    """Run consolidated validation across the 11 standard UK datasets and write reports."""
    print("\nAUTO VALUE AI - CONSOLIDATED UK DATA VALIDATION")
    print("=" * 55)

    results = []
    for filename in FILES:
        print(f"\nChecking: {filename}")
        result = validate_dataset(filename)
        results.append(result)

        print(
            f"  Status: {result['status']} | "
            f"Processed: {result['rows']} | "
            f"Quarantined: {result['quarantined_rows']} | "
            f"Raw: {result['raw_rows']}"
        )
        for error in result["errors"]:
            print(f"  [ERROR]   {error}")
        for warning in result["warnings"]:
            print(f"  [WARNING] {warning}")

    expected_q_files = {f"{Path(f).stem}_quarantine.csv" for f in FILES}
    extra_errors = []
    if QUARANTINE_DIR.exists():
        for q_path in sorted(QUARANTINE_DIR.glob("*.csv")):
            if q_path.name not in expected_q_files:
                msg = f"unexpected quarantine file: {q_path.name}"
                extra_errors.append(msg)
                print(f"  [ERROR]   {msg}")

    VALIDATION_REPORT.parent.mkdir(parents=True, exist_ok=True)
    VALIDATION_REPORT.write_text(
        build_validation_report(results, extra_errors=extra_errors),
        encoding="utf-8",
    )
    QUALITY_REPORT.write_text(build_quality_report(results), encoding="utf-8")

    total_errors = sum(len(r["errors"]) for r in results) + len(extra_errors)
    total_warnings = sum(len(r["warnings"]) for r in results)
    total_rows = sum(r["rows"] for r in results)
    total_quarantined = sum(r["quarantined_rows"] for r in results)

    print("\n" + "=" * 55)
    print(f"Files checked: {len(results)}")
    print(f"Processed ML-ready rows: {total_rows}")
    print(f"Quarantined rows: {total_quarantined}")
    print(f"Errors: {total_errors}")
    print(f"Warnings: {total_warnings}")
    print(f"Validation report saved: {VALIDATION_REPORT}")
    print(f"Quality report saved: {QUALITY_REPORT}")

    return 1 if total_errors else 0


if __name__ == "__main__":
    sys.exit(main())

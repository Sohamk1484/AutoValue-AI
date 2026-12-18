"""Build reproducible UK vehicle features without changing source datasets."""

from pathlib import Path
import hashlib
import json

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "data" / "processed" / "uk"
OUTPUT_DIR = ROOT / "data" / "features" / "uk"
REPORT_PATH = ROOT / "docs" / "uk_feature_engineering_report.md"

REFERENCE_YEAR = 2020

EXPECTED_FILES = {
    "audi.csv", "bmw.csv", "cclass.csv", "focus.csv",
    "ford.csv", "hyundi.csv", "merc.csv", "skoda.csv",
    "toyota.csv", "vauxhall.csv", "vw.csv",
}

REQUIRED_COLUMNS = {
    "model", "year", "price", "transmission", "mileage",
    "fuel_type", "tax", "mpg", "engine_size",
    "brand", "market", "currency", "source_file",
}

FEATURE_COLUMNS = [
    "brand", "model", "brand_model", "vehicle_age",
    "transmission", "mileage", "fuel_type",
    "engine_size", "tax", "mpg",
]

GROUP_COLUMNS = [
    "brand", "model", "year", "transmission", "mileage",
    "fuel_type", "engine_size",
]


def group_identifier(row):
    """Create a stable group ID without using target price or provenance."""
    values = []

    for column in GROUP_COLUMNS:
        value = row[column]

        if pd.isna(value):
            value = None
        elif column in {"brand", "model", "transmission", "fuel_type"}:
            value = str(value).strip().casefold()
        elif column in {"year", "mileage"}:
            value = int(value)
        else:
            value = float(value)

        values.append(value)

    payload = json.dumps(values, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def load_datasets():
    files = sorted(INPUT_DIR.glob("*.csv"))

    if not files:
        raise FileNotFoundError(f"No CSV datasets found in {INPUT_DIR}")

    found = {path.name for path in files}

    if found != EXPECTED_FILES:
        missing = sorted(EXPECTED_FILES - found)
        unexpected = sorted(found - EXPECTED_FILES)
        raise ValueError(
            f"Dataset file mismatch. Missing: {missing}; "
            f"Unexpected: {unexpected}"
        )

    frames = []

    for path in files:
        df = pd.read_csv(path)

        # Tax and MPG are optional in the original C-Class and Focus data.
        for optional_column in ("tax", "mpg"):
            if optional_column not in df.columns:
                df[optional_column] = float("nan")

        missing_columns = REQUIRED_COLUMNS - set(df.columns)
        if missing_columns:
            raise ValueError(
                f"{path.name} is missing columns: {sorted(missing_columns)}"
            )

        if not df["source_file"].eq(path.name).all():
            raise ValueError(f"Incorrect source_file metadata in {path.name}")

        if not df["market"].eq("UK").all():
            raise ValueError(f"Unexpected market value in {path.name}")

        if not df["currency"].eq("GBP").all():
            raise ValueError(f"Unexpected currency value in {path.name}")

        frames.append(df)

    return pd.concat(frames, ignore_index=True)


def validate_data(df):
    if df.empty:
        raise ValueError("The combined dataset is empty.")

    for column in [
        "brand", "model", "transmission", "fuel_type",
        "year", "price", "mileage", "engine_size",
    ]:
        if df[column].isna().any():
            raise ValueError(f"Required values are missing in {column}.")

    if (df["price"] <= 0).any():
        raise ValueError("Non-positive vehicle prices found.")

    if (df["mileage"] < 0).any():
        raise ValueError("Negative mileage found.")

    if not df["year"].between(1900, REFERENCE_YEAR).all():
        raise ValueError("Unexpected vehicle year found.")

    if (df["engine_size"] < 0).any():
        raise ValueError("Negative engine size found.")

    if not df["market"].eq("UK").all():
        raise ValueError("Non-UK records found.")

    if not df["currency"].eq("GBP").all():
        raise ValueError("Non-GBP records found.")


def build_features(df):
    """Create model inputs, target, group IDs and separate provenance."""
    validate_data(df)

    features = pd.DataFrame(index=df.index)

    features["brand"] = df["brand"].astype(str).str.strip()
    features["model"] = df["model"].astype(str).str.strip()

    features["brand_model"] = (
        features["brand"] + " | " + features["model"]
    )

    # Use vehicle age instead of year to avoid redundant inverse features.
    features["vehicle_age"] = REFERENCE_YEAR - df["year"]

    features["transmission"] = (
        df["transmission"].astype(str).str.strip()
    )
    features["mileage"] = df["mileage"]
    features["fuel_type"] = df["fuel_type"].astype(str).str.strip()
    features["engine_size"] = df["engine_size"]
    features["tax"] = df["tax"]
    features["mpg"] = df["mpg"]

    # Stable row references allow separate files to be joined safely.
    row_ids = pd.Series(
        range(len(df)), index=df.index, name="row_id"
    )

    features.insert(0, "row_id", row_ids)

    targets = pd.DataFrame({
        "row_id": row_ids,
        "price": df["price"].to_numpy(),
    })

    groups = pd.DataFrame({
        "row_id": row_ids,
        "group_id": df.apply(group_identifier, axis=1),
    })

    provenance = pd.DataFrame({
        "row_id": row_ids,
        "source_file": df["source_file"].to_numpy(),
    })

    return features, targets, groups, provenance


def create_report(df, features, targets, groups):
    missing = features[FEATURE_COLUMNS].isna().sum()
    zero_engine = df[df["engine_size"] == 0]

    lines = [
        "# UK Feature Engineering Report",
        "",
        "## Dataset summary",
        f"- Source datasets: {len(EXPECTED_FILES)}",
        f"- Total records: {len(df):,}",
        f"- Prediction target: `price` (GBP)",
        f"- Reference year for vehicle age: {REFERENCE_YEAR}",
        f"- Model input features: {len(FEATURE_COLUMNS)}",
        f"- Unique leakage-control groups: {groups['group_id'].nunique():,}",
        "",
        "## Features created",
        "",
        ", ".join(f"`{c}`" for c in FEATURE_COLUMNS),
        "",
        "## Missing values in model inputs",
        "",
        "| Feature | Missing records |",
        "|---|---:|",
    ]

    for column, count in missing.items():
        lines.append(f"| {column} | {count:,} |")

    lines += [
        "",
        "## Important data-quality observations",
        f"- Zero engine-size records retained: {len(zero_engine):,}",
        f"- Zero-tax records retained: {(df['tax'] == 0).sum():,}",
        f"- Extreme MPG records (below 10 or above 200): "
        f"{((df['mpg'] < 10) | (df['mpg'] > 200)).sum():,}",
        f"- Records with missing tax: {df['tax'].isna().sum():,}",
        f"- Records with missing MPG: {df['mpg'].isna().sum():,}",
        "",
        "## Leakage safeguards",
        "- Price is stored separately as the prediction target.",
        "- Source-file metadata is stored separately from model inputs.",
        "- Group IDs use vehicle specifications and exclude price.",
        "- Year is represented by vehicle_age; both are not used together.",
        "- No imputation, encoding, scaling, outlier removal or row deletion "
        "is performed here.",
        "- Missing tax and MPG values are preserved.",
        "",
        "## Important limitations",
        "- Group IDs are intended for group-aware dataset splitting.",
        "- Train-fitted imputation and encoding must happen later, using "
        "training data only.",
        "- Feature usefulness must be tested through validation; "
        "this report does not claim model performance.",
        "",
    ]

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main():
    print("Loading UK datasets...")
    df = load_datasets()

    print("Validating source data...")
    validate_data(df)

    print("Building features...")
    features, targets, groups, provenance = build_features(df)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    outputs = {
        "uk_features.csv": features,
        "uk_targets.csv": targets,
        "uk_groups.csv": groups,
        "uk_provenance.csv": provenance,
    }

    for filename, frame in outputs.items():
        frame.to_csv(OUTPUT_DIR / filename, index=False)

    create_report(df, features, targets, groups)

    print("\n========== FEATURE ENGINEERING COMPLETE ==========")
    print("Source records:", f"{len(df):,}")
    print("Feature records:", f"{len(features):,}")
    print("Target records:", f"{len(targets):,}")
    print("Unique groups:", f"{groups['group_id'].nunique():,}")
    print("Feature columns:", FEATURE_COLUMNS)
    print("Price included in features: NO")
    print("Source file included in features: NO")
    print("Original datasets modified: NO")
    print("\nOutput directory:", OUTPUT_DIR)
    print("Report:", REPORT_PATH)


if __name__ == "__main__":
    main()

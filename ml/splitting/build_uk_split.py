"""Create a deterministic, group-aware UK train/validation/test split."""

from itertools import combinations
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[2]
FEATURE_DIR = ROOT / "data" / "features" / "uk"
OUTPUT_DIR = ROOT / "data" / "splits" / "uk"
OUTPUT_PATH = OUTPUT_DIR / "uk_split.csv"
REPORT_PATH = ROOT / "docs" / "uk_data_split_report.md"

EXPECTED_ROWS = 108_539
EXPECTED_BRANDS = 9
RANDOM_STATE = 42
SPLIT_NAMES = {"train", "validation", "test"}


def load_inputs():
    """Load and validate the four feature-engineering outputs."""
    features = pd.read_csv(FEATURE_DIR / "uk_features.csv")
    targets = pd.read_csv(FEATURE_DIR / "uk_targets.csv")
    groups = pd.read_csv(FEATURE_DIR / "uk_groups.csv")

    for name, frame in (
        ("features", features),
        ("targets", targets),
        ("groups", groups),
    ):
        if "row_id" not in frame.columns:
            raise ValueError(f"{name} is missing row_id.")

        if frame["row_id"].isna().any():
            raise ValueError(f"{name} contains missing row_id values.")

        if frame["row_id"].duplicated().any():
            raise ValueError(f"{name} contains duplicate row_id values.")

    expected_ids = features["row_id"].tolist()

    for name, frame in (("targets", targets), ("groups", groups)):
        if frame["row_id"].tolist() != expected_ids:
            raise ValueError(
                f"{name} row IDs do not match feature row IDs and order."
            )

    if len(features) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS:,} feature rows; found {len(features):,}."
        )

    if not {"brand", "row_id"}.issubset(features.columns):
        raise ValueError("Features must contain brand and row_id.")

    if not {"price", "row_id"}.issubset(targets.columns):
        raise ValueError("Targets must contain price and row_id.")

    if not {"group_id", "row_id"}.issubset(groups.columns):
        raise ValueError("Groups must contain group_id and row_id.")

    if groups["group_id"].isna().any():
        raise ValueError("Missing group IDs found.")

    if features["brand"].isna().any():
        raise ValueError("Missing brand values found.")

    if targets["price"].isna().any() or (targets["price"] <= 0).any():
        raise ValueError("Missing or non-positive target prices found.")

    return features, targets, groups


def build_group_summary(features, targets, groups):
    """Create one row per group, using its brand and median target price."""
    data = features[["row_id", "brand"]].merge(
        targets[["row_id", "price"]],
        on="row_id",
        validate="one_to_one",
    ).merge(
        groups[["row_id", "group_id"]],
        on="row_id",
        validate="one_to_one",
    )

    brand_counts = data.groupby("group_id")["brand"].nunique()

    if (brand_counts != 1).any():
        raise ValueError("A group contains records from multiple brands.")

    summary = (
        data.groupby("group_id", as_index=False)
        .agg(
            brand=("brand", "first"),
            median_price=("price", "median"),
            record_count=("row_id", "size"),
        )
        .sort_values(["brand", "group_id"], kind="stable")
        .reset_index(drop=True)
    )

    if summary["group_id"].duplicated().any():
        raise ValueError("Group summary contains duplicate group IDs.")

    # Four price bands are calculated independently within each brand.
    summary["price_quartile"] = (
        summary.groupby("brand", sort=False)["median_price"]
        .transform(
            lambda values: pd.qcut(
                values.rank(method="first"),
                q=4,
                labels=False,
            )
        )
        .astype(int)
    )

    summary["stratum"] = (
        summary["brand"].astype(str)
        + "_Q"
        + summary["price_quartile"].astype(str)
    )

    return summary


def assign_group_splits(summary):
    """Split groups, never individual vehicle records."""
    if summary["stratum"].value_counts().min() < 2:
        raise ValueError("Every stratum needs at least two groups.")

    remaining, test = train_test_split(
        summary,
        test_size=0.15,
        random_state=RANDOM_STATE,
        stratify=summary["stratum"],
    )

    train, validation = train_test_split(
        remaining,
        test_size=0.15 / 0.85,
        random_state=RANDOM_STATE,
        stratify=remaining["stratum"],
    )

    assignments = pd.concat([
        train[["group_id"]].assign(split="train"),
        validation[["group_id"]].assign(split="validation"),
        test[["group_id"]].assign(split="test"),
    ], ignore_index=True)

    if assignments["group_id"].duplicated().any():
        raise ValueError("A group was assigned more than once.")

    return assignments


def validate_split(features, groups, assignments):
    """Check complete coverage, valid labels, and zero group leakage."""
    if assignments["group_id"].duplicated().any():
        raise ValueError("Duplicate group assignments found.")

    if set(assignments["split"].unique()) != SPLIT_NAMES:
        raise ValueError("Missing or unexpected split labels.")

    if set(assignments["group_id"]) != set(groups["group_id"]):
        raise ValueError("Split assignments do not cover every group.")

    result = groups[["row_id", "group_id"]].merge(
        assignments,
        on="group_id",
        how="left",
        validate="many_to_one",
    )

    if result["split"].isna().any():
        raise ValueError("Some records have no split assignment.")

    if len(result) != len(features):
        raise ValueError("Split output row count does not match features.")

    if result["row_id"].duplicated().any():
        raise ValueError("Duplicate row IDs found in split output.")

    partitions = {
        name: set(result.loc[result["split"] == name, "group_id"])
        for name in SPLIT_NAMES
    }

    for first, second in combinations(sorted(SPLIT_NAMES), 2):
        if partitions[first] & partitions[second]:
            raise ValueError(f"Group leakage: {first} vs {second}.")

    for name in SPLIT_NAMES:
        brands = set(
            features.loc[
                result["split"].eq(name).to_numpy(), "brand"
            ].unique()
        )
        if brands != set(features["brand"].unique()):
            raise ValueError(f"Brand coverage failure in {name}.")

    return result[["row_id", "group_id", "split"]]


def create_report(features, targets, groups, result):
    """Write a summary of the final split and its safeguards."""
    merged = features[["row_id", "brand"]].merge(
        targets[["row_id", "price"]],
        on="row_id",
        validate="one_to_one",
    ).merge(
        result[["row_id", "split"]],
        on="row_id",
        validate="one_to_one",
    )

    lines = [
        "# UK Dataset Split Report",
        "",
        "## Split design",
        "- Strategy: group-aware 70/15/15 train/validation/test.",
        "- Random state: 42.",
        "- Groups are assigned as indivisible units.",
        "- Stratification uses brand and within-brand group median-price quartile.",
        "- Price is used for stratification only, never as a model feature.",
        "- All preprocessing must be fitted on training data only.",
        "- The test set must remain untouched until final model evaluation.",
        "",
        "## Dataset summary",
        f"- Records: {len(features):,}",
        f"- Unique groups: {groups['group_id'].nunique():,}",
        f"- Brands: {features['brand'].nunique()}",
        "",
        "## Partition sizes",
        "",
        "| Partition | Records | Record share | Groups |",
        "|---|---:|---:|---:|",
    ]

    for name in ("train", "validation", "test"):
        subset = result[result["split"] == name]
        count = len(subset)
        lines.append(
            f"| {name} | {count:,} | {count / len(result):.2%} "
            f"| {subset['group_id'].nunique():,} |"
        )

    lines += [
        "",
        "## Price distribution",
        "",
        "| Partition | Median price (GBP) |",
        "|---|---:|",
    ]

    for name in ("train", "validation", "test"):
        median = merged.loc[
            merged["split"] == name, "price"
        ].median()
        lines.append(f"| {name} | £{median:,.2f} |")

    lines += [
        "",
        "## Leakage and integrity checks",
        "- Every source row receives exactly one assignment.",
        "- Every group belongs to exactly one partition.",
        "- No group overlaps between partitions.",
        "- All brands appear in every partition.",
        "- Feature and target CSV files are not modified.",
        "- The split assignment is metadata, not a model feature.",
        "",
        "## Evaluation policy",
        "- Train: model fitting.",
        "- Validation: model selection and tuning.",
        "- Test: final evaluation only, after decisions are complete.",
        "",
    ]

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main():
    print("Loading feature-engineering outputs...")
    features, targets, groups = load_inputs()

    print("Building group summary...")
    summary = build_group_summary(features, targets, groups)

    print("Assigning train, validation and test groups...")
    assignments = assign_group_splits(summary)

    print("Validating split integrity...")
    result = validate_split(features, groups, assignments)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_PATH, index=False)

    create_report(features, targets, groups, result)

    print("\n========== UK DATA SPLIT COMPLETE ==========")
    print(f"Records: {len(result):,}")
    print(f"Groups: {result['group_id'].nunique():,}")

    for name in ("train", "validation", "test"):
        subset = result[result["split"] == name]
        print(
            f"{name:12} {len(subset):,} records "
            f"({len(subset) / len(result):.2%}), "
            f"{subset['group_id'].nunique():,} groups"
        )

    print("Group leakage: NONE")
    print("All brands represented in all partitions: YES")
    print(f"Split file: {OUTPUT_PATH}")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()

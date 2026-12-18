
"""Evaluate tuned Extra Trees validation performance by UK car brand."""

import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import Pipeline

from ml.models.run_uk_baselines import (
    MODEL_FEATURES,
    ROOT,
    build_preprocessor,
    calculate_metrics,
)


SPLIT_PATH = ROOT / "data/splits/uk/uk_split.csv"
FEATURE_PATH = ROOT / "data/features/uk/uk_features.csv"
TARGET_PATH = ROOT / "data/features/uk/uk_targets.csv"

CSV_REPORT = ROOT / "docs/uk_tuned_extra_trees_brand_results.csv"
MD_REPORT = ROOT / "docs/uk_tuned_extra_trees_brand_results.md"

EXPECTED_BRANDS = {
    "Audi",
    "BMW",
    "Ford",
    "Hyundai",
    "Mercedes-Benz",
    "Skoda",
    "Toyota",
    "Vauxhall",
    "Volkswagen",
}


def load_train_validation_data():
    """Load and validate training and validation records only."""

    splits = pd.read_csv(SPLIT_PATH)

    selected = splits.loc[
        splits["split"].isin(["train", "validation"]),
        ["row_id", "group_id", "split"],
    ].copy()

    if selected.empty:
        raise ValueError(
            "No training or validation records were found."
        )

    if selected["row_id"].isna().any():
        raise ValueError(
            "Missing row IDs in selected partitions."
        )

    if selected["row_id"].duplicated().any():
        raise ValueError(
            "Duplicate row IDs in selected partitions."
        )

    if selected["group_id"].isna().any():
        raise ValueError("Missing group IDs.")

    train_splits = selected[
        selected["split"] == "train"
    ]

    validation_splits = selected[
        selected["split"] == "validation"
    ]

    if train_splits.empty:
        raise ValueError("Training partition is empty.")

    if validation_splits.empty:
        raise ValueError("Validation partition is empty.")

    train_groups = set(train_splits["group_id"])
    validation_groups = set(validation_splits["group_id"])

    if train_groups.intersection(validation_groups):
        raise ValueError(
            "Training and validation groups overlap."
        )

    selected_ids = set(selected["row_id"])

    features = pd.read_csv(
        FEATURE_PATH,
        usecols=["row_id"] + MODEL_FEATURES + ["brand"],
    )

    features = features[
        features["row_id"].isin(selected_ids)
    ].copy()

    if features["row_id"].isna().any():
        raise ValueError("Missing feature row IDs.")

    if features["row_id"].duplicated().any():
        raise ValueError("Duplicate feature row IDs.")

    if len(features) != len(selected):
        raise ValueError(
            "Some training or validation feature records are missing."
        )

    if set(features["row_id"]) != selected_ids:
        raise ValueError(
            "Feature row IDs do not match selected partition IDs."
        )

    target_chunks = []

    for chunk in pd.read_csv(
        TARGET_PATH,
        usecols=["row_id", "price"],
        chunksize=10_000,
    ):
        matched = chunk[
            chunk["row_id"].isin(selected_ids)
        ]

        if not matched.empty:
            target_chunks.append(matched)

    if not target_chunks:
        raise ValueError(
            "No training or validation targets were found."
        )

    targets = pd.concat(
        target_chunks,
        ignore_index=True,
    )

    if targets["row_id"].isna().any():
        raise ValueError("Missing target row IDs.")

    if targets["row_id"].duplicated().any():
        raise ValueError("Duplicate target row IDs.")

    if len(targets) != len(selected):
        raise ValueError(
            "Some training or validation target records are missing."
        )

    if set(targets["row_id"]) != selected_ids:
        raise ValueError(
            "Target row IDs do not match selected partition IDs."
        )

    data = (
        selected
        .merge(
            features,
            on="row_id",
            how="left",
            validate="one_to_one",
        )
        .merge(
            targets,
            on="row_id",
            how="left",
            validate="one_to_one",
        )
    )

    if len(data) != len(selected):
        raise ValueError(
            "Merged record count does not match selected partitions."
        )

    if set(data["row_id"]) != selected_ids:
        raise ValueError(
            "Merged row IDs do not match selected partition IDs."
        )

    if data["brand"].isna().any():
        raise ValueError("Missing brand values.")

    if data["price"].isna().any():
        raise ValueError(
            "Missing training or validation target values."
        )

    if data[MODEL_FEATURES].isna().all(axis=1).any():
        raise ValueError("Entire feature rows are missing.")

    try:
        prices = data["price"].to_numpy(dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Training and validation prices must be numeric."
        ) from error

    if not np.isfinite(prices).all():
        raise ValueError(
            "Actual prices contain non-finite values."
        )

    if (prices <= 0).any():
        raise ValueError(
            "Actual prices must be positive for percentage errors."
        )

    data["price"] = prices

    train = data[
        data["split"] == "train"
    ].copy()

    validation = data[
        data["split"] == "validation"
    ].copy()

    if train.empty or validation.empty:
        raise ValueError(
            "Training or validation partition is empty."
        )

    return train, validation


def summarize_by_brand(validation, predictions):
    """Calculate overall and brand-level regression metrics."""

    predictions = np.asarray(predictions, dtype=float)

    if len(validation) != len(predictions):
        raise ValueError(
            "Prediction count does not match validation rows."
        )

    if len(predictions) == 0:
        raise ValueError(
            "No validation predictions were supplied."
        )

    if not np.isfinite(predictions).all():
        raise ValueError(
            "Predictions contain non-finite values."
        )

    if validation["brand"].isna().any():
        raise ValueError(
            "Validation data contains missing brands."
        )

    try:
        actual_all = validation["price"].to_numpy(dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Actual prices must be numeric."
        ) from error

    if not np.isfinite(actual_all).all():
        raise ValueError(
            "Actual prices contain non-finite values."
        )

    if (actual_all <= 0).any():
        raise ValueError(
            "Actual prices must be positive."
        )

    evaluated = validation[
        ["brand", "price"]
    ].copy()

    evaluated["predicted_price"] = predictions
    evaluated["error"] = predictions - actual_all
    evaluated["absolute_error"] = evaluated["error"].abs()
    evaluated["absolute_percentage_error"] = (
        evaluated["absolute_error"] / actual_all * 100
    )

    results = []

    for brand, group in evaluated.groupby(
        "brand",
        sort=True,
    ):
        actual = group["price"].to_numpy(dtype=float)
        predicted = group["predicted_price"].to_numpy(dtype=float)

        if len(actual) < 2 or np.all(actual == actual[0]):
            r2 = np.nan

            metrics = {
                "MAE": float(
                    np.mean(np.abs(actual - predicted))
                ),
                "RMSE": float(
                    np.sqrt(np.mean((actual - predicted) ** 2))
                ),
            }
        else:
            metrics = calculate_metrics(
                actual,
                predicted,
            )
            r2 = metrics["R2"]

        results.append({
            "brand": brand,
            "records": len(group),
            "actual_median_gbp": float(np.median(actual)),
            "MAE_gbp": metrics["MAE"],
            "RMSE_gbp": metrics["RMSE"],
            "R2": r2,
            "mean_error_gbp": float(group["error"].mean()),
            "median_absolute_error_gbp": float(
                group["absolute_error"].median()
            ),
            "MdAPE_percent": float(
                group["absolute_percentage_error"].median()
            ),
        })

    brand_results = pd.DataFrame(results)

    overall_metrics = calculate_metrics(
        actual_all,
        predictions,
    )

    overall = {
        "records": len(validation),
        "MAE_gbp": overall_metrics["MAE"],
        "RMSE_gbp": overall_metrics["RMSE"],
        "R2": overall_metrics["R2"],
        "mean_error_gbp": float(
            evaluated["error"].mean()
        ),
        "median_absolute_error_gbp": float(
            evaluated["absolute_error"].median()
        ),
        "MdAPE_percent": float(
            evaluated["absolute_percentage_error"].median()
        ),
    }

    return brand_results, overall


def write_report(results, overall, train_count, validation_count):
    """Write CSV and Markdown evaluation reports."""

    if results.empty:
        raise ValueError(
            "Cannot write a brand report without evaluation results."
        )

    if results["brand"].isna().any():
        raise ValueError(
            "Cannot write a report containing missing brands."
        )

    results.to_csv(
        CSV_REPORT,
        index=False,
    )

    lowest = results.loc[
        results["MAE_gbp"].idxmin()
    ]

    highest = results.loc[
        results["MAE_gbp"].idxmax()
    ]

    largest_bias = results.loc[
        results["mean_error_gbp"].abs().idxmax()
    ]

    lines = [
        "# Tuned Extra Trees — Brand-Level Validation",
        "",
        "## Model configuration",
        "- ExtraTreesRegressor with 200 trees.",
        "- min_samples_leaf=2.",
        "- max_features=0.8.",
        "- max_depth=None.",
        "- random_state=42.",
        "- Existing project preprocessing and features reused.",
        "",
        "## Evaluation design",
        "- Model fitted using training records only.",
        "- Validation records used for evaluation only.",
        "- Test partition was not loaded.",
        "- Group overlap between training and validation is checked.",
        "- No raw or processed source datasets were modified.",
        "",
        "## Dataset",
        f"- Training records: {train_count:,}",
        f"- Validation records: {validation_count:,}",
        f"- Brands evaluated: {len(results)}",
        "",
        "## Overall validation results",
        "",
        "| Records | MAE (£) | RMSE (£) | R² | Mean error (£) | Median absolute error (£) | MdAPE (%) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| {overall['records']:,} "
            f"| £{overall['MAE_gbp']:,.2f} "
            f"| £{overall['RMSE_gbp']:,.2f} "
            f"| {overall['R2']:.4f} "
            f"| £{overall['mean_error_gbp']:,.2f} "
            f"| £{overall['median_absolute_error_gbp']:,.2f} "
            f"| {overall['MdAPE_percent']:.2f} |"
        ),
        "",
        "## Brand-level results",
        "",
        "| Brand | Records | Actual median (£) | MAE (£) | RMSE (£) | R² | Mean error (£) | Median absolute error (£) | MdAPE (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for row in results.itertuples(index=False):
        r2_text = (
            "N/A"
            if pd.isna(row.R2)
            else f"{row.R2:.4f}"
        )

        lines.append(
            f"| {row.brand} | {row.records:,} "
            f"| £{row.actual_median_gbp:,.2f} "
            f"| £{row.MAE_gbp:,.2f} "
            f"| £{row.RMSE_gbp:,.2f} "
            f"| {r2_text} "
            f"| £{row.mean_error_gbp:,.2f} "
            f"| £{row.median_absolute_error_gbp:,.2f} "
            f"| {row.MdAPE_percent:.2f} |"
        )

    lines += [
        "",
        "## Key observations",
        (
            f"- Lowest MAE: {lowest['brand']} "
            f"(£{lowest['MAE_gbp']:,.2f})."
        ),
        (
            f"- Highest MAE: {highest['brand']} "
            f"(£{highest['MAE_gbp']:,.2f})."
        ),
        (
            f"- Largest absolute mean error: {largest_bias['brand']} "
            f"(£{largest_bias['mean_error_gbp']:,.2f})."
        ),
        "- Positive mean error means overprediction on average.",
        "- Negative mean error means underprediction on average.",
        "- MdAPE is the median absolute percentage error.",
        "- R² is shown as N/A when it is mathematically undefined.",
        "",
        "## Interpretation cautions",
        "- These are validation results, not final test results.",
        "- Validation data has been used in earlier model selection.",
        "- Brand comparisons can be affected by sample size, price range,",
        "  model mix and data quality.",
        "- The untouched test partition must be reserved for final evaluation.",
        "",
    ]

    MD_REPORT.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def main():
    """Fit the selected model and evaluate each UK car brand."""

    print("Loading training and validation records only...")

    train, validation = load_train_validation_data()

    model = Pipeline([
        (
            "preprocessor",
            build_preprocessor(scale_numeric=False),
        ),
        (
            "model",
            ExtraTreesRegressor(
                n_estimators=200,
                min_samples_leaf=2,
                max_features=0.8,
                max_depth=None,
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ])

    print("Training tuned Extra Trees model...")

    model.fit(
        train[MODEL_FEATURES],
        train["price"],
    )

    print("Predicting validation records...")

    predictions = model.predict(
        validation[MODEL_FEATURES]
    )

    if not np.isfinite(predictions).all():
        raise ValueError(
            "Model generated non-finite validation predictions."
        )

    print("Calculating brand-level metrics...")

    results, overall = summarize_by_brand(
        validation,
        predictions,
    )

    found_brands = set(results["brand"])

    if found_brands != EXPECTED_BRANDS:
        raise ValueError(
            f"Expected brands {sorted(EXPECTED_BRANDS)}, "
            f"found {sorted(found_brands)}."
        )

    if len(results) != len(EXPECTED_BRANDS):
        raise ValueError(
            f"Expected {len(EXPECTED_BRANDS)} brands, "
            f"found {len(results)}."
        )

    write_report(
        results,
        overall,
        len(train),
        len(validation),
    )

    print("\n========== OVERALL VALIDATION RESULTS ==========")

    for key, value in overall.items():
        print(f"{key}: {value}")

    print("\n========== BRAND-LEVEL VALIDATION RESULTS ==========")

    print(
        results.to_string(
            index=False,
            float_format=lambda value: f"{value:,.2f}",
        )
    )

    print("\nTest partition loaded into modeling data: NO")
    print(f"CSV report: {CSV_REPORT}")
    print(f"Markdown report: {MD_REPORT}")


if __name__ == "__main__":
    main()

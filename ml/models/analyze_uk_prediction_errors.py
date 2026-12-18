
"""Analyze tuned Extra Trees prediction errors on UK validation data."""

import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import Pipeline

from ml.models.run_uk_baselines import (
    MODEL_FEATURES,
    ROOT,
    build_preprocessor,
)

from ml.models.evaluate_uk_tuned_extra_trees import (
    load_train_validation_data,
)


REPORT_DIR = ROOT / "docs"

PRICE_BINS = [0, 5000, 10000, 15000, 20000, 30000, np.inf]

PRICE_LABELS = [
    "Under £5,000",
    "£5,000–£10,000",
    "£10,000–£15,000",
    "£15,000–£20,000",
    "£20,000–£30,000",
    "Above £30,000",
]

AGE_BINS = [-1, 2, 5, 8, 12, np.inf]

AGE_LABELS = [
    "0–2 years",
    "3–5 years",
    "6–8 years",
    "9–12 years",
    "13+ years",
]

MILEAGE_BINS = [-1, 10000, 30000, 60000, 100000, np.inf]

MILEAGE_LABELS = [
    "Under 10,000",
    "10,000–30,000",
    "30,000–60,000",
    "60,000–100,000",
    "Above 100,000",
]


def calculate_error_summary(data, group_column):
    """Calculate prediction error metrics for each category."""

    required_columns = {
        group_column,
        "price",
        "predicted_price",
    }

    missing_columns = required_columns.difference(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns for error summary: {sorted(missing_columns)}."
        )

    if data.empty:
        raise ValueError("Cannot summarize an empty dataset.")

    if data[group_column].isna().any():
        raise ValueError(
            f"Missing values found in grouping column: {group_column}."
        )

    actual_all = data["price"].to_numpy(dtype=float)
    predicted_all = data["predicted_price"].to_numpy(dtype=float)

    if not np.isfinite(actual_all).all():
        raise ValueError("Actual prices contain non-finite values.")

    if not np.isfinite(predicted_all).all():
        raise ValueError("Predictions contain non-finite values.")

    if (actual_all <= 0).any():
        raise ValueError("Actual prices must be positive.")

    results = []

    for category, group in data.groupby(
        group_column,
        observed=False,
        dropna=False,
    ):
        actual = group["price"].to_numpy(dtype=float)
        predicted = group["predicted_price"].to_numpy(dtype=float)

        errors = predicted - actual
        absolute_errors = np.abs(errors)

        results.append({
            "category": str(category),
            "records": len(group),
            "actual_median_gbp": float(np.median(actual)),
            "MAE_gbp": float(np.mean(absolute_errors)),
            "RMSE_gbp": float(np.sqrt(np.mean(errors ** 2))),
            "mean_error_gbp": float(np.mean(errors)),
            "median_absolute_error_gbp": float(
                np.median(absolute_errors)
            ),
            "MdAPE_percent": float(
                np.median(absolute_errors / actual) * 100
            ),
        })

    summary = pd.DataFrame(results)

    if summary.empty:
        raise ValueError(
            f"No error summary results produced for {group_column}."
        )

    return summary


def build_prediction_results(validation, predictions):
    """Attach predictions and error information to validation records."""

    required_columns = {
        "row_id",
        "brand",
        "model",
        "vehicle_age",
        "price",
        "mileage",
        "fuel_type",
        "transmission",
    }

    missing_columns = required_columns.difference(validation.columns)

    if missing_columns:
        raise ValueError(
            f"Missing validation columns: {sorted(missing_columns)}."
        )

    if validation.empty:
        raise ValueError("Validation dataset is empty.")

    if validation["row_id"].isna().any():
        raise ValueError("Validation data contains missing row IDs.")

    predictions = np.asarray(predictions, dtype=float)

    if len(validation) != len(predictions):
        raise ValueError(
            "Prediction count does not match validation rows."
        )

    if len(predictions) == 0:
        raise ValueError("No predictions were supplied.")

    if not np.isfinite(predictions).all():
        raise ValueError("Predictions contain non-finite values.")

    numeric_columns = [
        "price",
        "vehicle_age",
        "mileage",
    ]

    for column in numeric_columns:
        try:
            values = validation[column].to_numpy(dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Validation column {column} must be numeric."
            ) from error

        if not np.isfinite(values).all():
            raise ValueError(
                f"Validation column {column} contains non-finite values."
            )

    if (validation["price"] <= 0).any():
        raise ValueError("Actual prices must be positive.")

    if (validation["vehicle_age"] < 0).any():
        raise ValueError("Vehicle age cannot be negative.")

    if (validation["mileage"] < 0).any():
        raise ValueError("Mileage cannot be negative.")

    category_columns = [
        "brand",
        "model",
        "fuel_type",
        "transmission",
    ]

    for column in category_columns:
        if validation[column].isna().any():
            raise ValueError(
                f"Validation data contains missing {column} values."
            )

    results = validation.copy()

    results["price"] = results["price"].astype(float)
    results["vehicle_age"] = results["vehicle_age"].astype(float)
    results["mileage"] = results["mileage"].astype(float)

    results["predicted_price"] = predictions

    results["error_gbp"] = (
        results["predicted_price"] - results["price"]
    )

    results["absolute_error_gbp"] = results["error_gbp"].abs()

    results["absolute_percentage_error"] = (
        results["absolute_error_gbp"] / results["price"] * 100
    )

    results["price_range"] = pd.cut(
        results["price"],
        bins=PRICE_BINS,
        labels=PRICE_LABELS,
        right=False,
    )

    results["age_range"] = pd.cut(
        results["vehicle_age"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
    )

    # right=False ensures exact mileage boundaries enter the next range.
    # For example, 10,000 miles belongs to 10,000–30,000.

    results["mileage_range"] = pd.cut(
        results["mileage"],
        bins=MILEAGE_BINS,
        labels=MILEAGE_LABELS,
        right=False,
    )

    range_columns = [
        "price_range",
        "age_range",
        "mileage_range",
    ]

    for column in range_columns:
        if results[column].isna().any():
            raise ValueError(
                f"Some records could not be assigned to {column}."
            )

    if len(results) != len(validation):
        raise ValueError(
            "Prediction results do not match validation record count."
        )

    return results


def validate_analysis_outputs(results, summaries, largest_errors):
    """Validate all analysis outputs before writing reports."""

    if results.empty:
        raise ValueError("Prediction analysis produced no results.")

    if results["row_id"].isna().any():
        raise ValueError("Prediction analysis contains missing row IDs.")

    if results["row_id"].duplicated().any():
        raise ValueError(
            "Prediction analysis contains duplicate row IDs."
        )

    if len(largest_errors) != min(20, len(results)):
        raise ValueError(
            "Largest-error report has an unexpected record count."
        )

    if len(summaries) != 7:
        raise ValueError(
            "Expected seven grouped error summaries."
        )

    for name, summary in summaries.items():
        if summary.empty:
            raise ValueError(
                f"The {name} error summary is empty."
            )

        if summary["records"].sum() != len(results):
            raise ValueError(
                f"The {name} summary does not account for every record."
            )

        metric_columns = [
            "actual_median_gbp",
            "MAE_gbp",
            "RMSE_gbp",
            "mean_error_gbp",
            "median_absolute_error_gbp",
            "MdAPE_percent",
        ]

        if not np.isfinite(
            summary[metric_columns].to_numpy(dtype=float)
        ).all():
            raise ValueError(
                f"The {name} summary contains non-finite metrics."
            )


def main():
    """Train the selected model and analyze validation prediction errors."""

    print("Loading training and validation data...")

    train, validation = load_train_validation_data()

    print("Training records:", f"{len(train):,}")
    print("Validation records:", f"{len(validation):,}")
    print("Test partition loaded: NO")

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

    print("\nTraining tuned Extra Trees model...")

    model.fit(
        train[MODEL_FEATURES],
        train["price"],
    )

    print("Generating validation predictions...")

    predictions = model.predict(
        validation[MODEL_FEATURES]
    )

    results = build_prediction_results(
        validation,
        predictions,
    )

    summaries = {
        "price": calculate_error_summary(
            results,
            "price_range",
        ),
        "age": calculate_error_summary(
            results,
            "age_range",
        ),
        "mileage": calculate_error_summary(
            results,
            "mileage_range",
        ),
        "brand": calculate_error_summary(
            results,
            "brand",
        ),
        "transmission": calculate_error_summary(
            results,
            "transmission",
        ),
        "fuel_type": calculate_error_summary(
            results,
            "fuel_type",
        ),
        "model": calculate_error_summary(
            results,
            "model",
        ),
    }

    largest_errors = results.nlargest(
        20,
        "absolute_error_gbp",
    )[
        [
            "row_id",
            "brand",
            "model",
            "vehicle_age",
            "price",
            "predicted_price",
            "error_gbp",
            "absolute_error_gbp",
            "absolute_percentage_error",
            "mileage",
            "fuel_type",
            "transmission",
        ]
    ].copy()

    validate_analysis_outputs(
        results,
        summaries,
        largest_errors,
    )

    # Save detailed validation predictions.

    prediction_path = (
        REPORT_DIR / "uk_prediction_error_details.csv"
    )

    largest_path = (
        REPORT_DIR / "uk_largest_prediction_errors.csv"
    )

    results.to_csv(
        prediction_path,
        index=False,
    )

    largest_errors.to_csv(
        largest_path,
        index=False,
    )

    # Save grouped analysis CSV files.

    for name, summary in summaries.items():
        summary.to_csv(
            REPORT_DIR / f"uk_prediction_errors_by_{name}.csv",
            index=False,
        )

    # Build Markdown report.

    lines = [
        "# UK Tuned Extra Trees — Prediction Error Analysis",
        "",
        "## Evaluation setup",
        "- Tuned Extra Trees configuration unchanged.",
        "- Model trained on the training partition.",
        "- Predictions evaluated on the validation partition.",
        "- Test partition not loaded or used.",
        f"- Training records: {len(train):,}.",
        f"- Validation records: {len(validation):,}.",
        "",
        "## Overall validation errors",
        f"- MAE: £{results['absolute_error_gbp'].mean():,.2f}.",
        (
            "- RMSE: £"
            f"{np.sqrt(np.mean(results['error_gbp'] ** 2)):,.2f}."
        ),
        (
            "- Mean error: £"
            f"{results['error_gbp'].mean():,.2f}."
        ),
        (
            "- Median absolute percentage error: "
            f"{results['absolute_percentage_error'].median():.2f}%."
        ),
    ]

    for name, summary in summaries.items():
        lines.extend([
            "",
            f"## Errors by {name.replace('_', ' ')}",
            "",
            summary.to_markdown(index=False),
        ])

    lines.extend([
        "",
        "## Twenty largest individual prediction errors",
        "",
        largest_errors.to_markdown(index=False),
        "",
        "## Error interpretation",
        "- Positive error means the model overpredicted the price.",
        "- Negative error means the model underpredicted the price.",
        "- Small category sizes should be interpreted cautiously.",
        "- Large errors identify records for investigation, not automatic removal.",
        "- No records were removed or modified.",
        "",
    ])

    report_path = (
        REPORT_DIR / "uk_prediction_error_analysis.md"
    )

    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\n========== PREDICTION ERROR ANALYSIS ==========")

    for name, summary in summaries.items():
        print(f"\n--- By {name} ---")
        print(summary.to_string(index=False))

    print("\n--- Twenty largest prediction errors ---")

    print(
        largest_errors.to_string(index=False)
    )

    print("\nTest partition used: NO")

    print("\nGenerated reports:")
    print(report_path)
    print(prediction_path)
    print(largest_path)
    print("Seven grouped CSV reports generated.")


if __name__ == "__main__":
    main()

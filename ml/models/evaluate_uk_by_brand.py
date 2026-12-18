"""Evaluate UK Random Forest validation performance by brand."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from ml.models.run_uk_baselines import (
    MODEL_FEATURES,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    build_preprocessor,
    load_training_validation_data,
    calculate_metrics,
)


ROOT = Path(__file__).resolve().parents[2]
CSV_REPORT = ROOT / "docs/uk_brand_validation_results.csv"
MD_REPORT = ROOT / "docs/uk_brand_validation_results.md"


def summarize_by_brand(validation, predictions):
    """Calculate independent validation metrics for each brand."""
    if len(validation) != len(predictions):
        raise ValueError("Prediction count does not match validation rows.")

    if not np.isfinite(predictions).all():
        raise ValueError("Predictions contain non-finite values.")

    evaluated = validation[["brand", "price"]].copy()
    evaluated["predicted_price"] = predictions
    evaluated["error"] = (
        evaluated["predicted_price"] - evaluated["price"]
    )
    evaluated["absolute_error"] = evaluated["error"].abs()

    results = []

    for brand, group in evaluated.groupby("brand", sort=True):
        actual = group["price"].to_numpy()
        predicted = group["predicted_price"].to_numpy()

        metrics = calculate_metrics(actual, predicted)

        results.append({
            "brand": brand,
            "records": len(group),
            "actual_median_gbp": float(np.median(actual)),
            "MAE_gbp": metrics["MAE"],
            "RMSE_gbp": metrics["RMSE"],
            "R2": metrics["R2"],
            "mean_error_gbp": float(group["error"].mean()),
            "median_absolute_error_gbp": float(
                group["absolute_error"].median()
            ),
        })

    return pd.DataFrame(results)


def write_report(results, train_count, validation_count):
    """Write brand-level CSV and Markdown reports."""
    results.to_csv(CSV_REPORT, index=False)

    lines = [
        "# UK Random Forest — Brand-Level Validation",
        "",
        "## Evaluation design",
        "- Model: RandomForestRegressor, 200 trees.",
        "- Training records used for fitting only.",
        "- Validation records used for evaluation.",
        "- Test partition was not loaded or evaluated.",
        "- Same features and preprocessing as the initial baseline.",
        "- No hyperparameter tuning performed.",
        "",
        "## Dataset",
        f"- Training records: {train_count:,}",
        f"- Validation records: {validation_count:,}",
        f"- Brands evaluated: {len(results)}",
        "",
        "## Brand-level results",
        "",
        "| Brand | Records | Median actual (£) | MAE (£) | RMSE (£) | R² | Mean error (£) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for row in results.itertuples(index=False):
        lines.append(
            f"| {row.brand} | {row.records:,} "
            f"| £{row.actual_median_gbp:,.2f} "
            f"| £{row.MAE_gbp:,.2f} "
            f"| £{row.RMSE_gbp:,.2f} "
            f"| {row.R2:.4f} "
            f"| £{row.mean_error_gbp:,.2f} |"
        )

    hardest = results.sort_values("MAE_gbp", ascending=False).iloc[0]
    easiest = results.sort_values("MAE_gbp", ascending=True).iloc[0]

    lines += [
        "",
        "## Initial observations",
        f"- Highest MAE: {hardest['brand']} "
        f"(£{hardest['MAE_gbp']:,.2f}).",
        f"- Lowest MAE: {easiest['brand']} "
        f"(£{easiest['MAE_gbp']:,.2f}).",
        "- Positive mean error indicates average overprediction.",
        "- Negative mean error indicates average underprediction.",
        "- R² is calculated independently within each brand.",
        "",
        "## Interpretation cautions",
        "- Brand-level metrics are based on this validation partition.",
        "- Differences may reflect sample size, price range, model mix "
        "and data quality.",
        "- These results do not establish performance on unseen markets "
        "or the untouched test partition.",
        "- No records were removed or altered.",
        "",
    ]

    MD_REPORT.write_text("\n".join(lines), encoding="utf-8")


def main():
    print("Loading training and validation data...")
    train, validation = load_training_validation_data()

    model = Pipeline([
        ("preprocessor", build_preprocessor(scale_numeric=False)),
        ("model", RandomForestRegressor(
            n_estimators=200,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )),
    ])

    print("Training Random Forest...")
    model.fit(train[MODEL_FEATURES], train["price"])

    print("Predicting validation records...")
    predictions = model.predict(validation[MODEL_FEATURES])

    print("Calculating brand-level metrics...")
    results = summarize_by_brand(validation, predictions)

    if len(results) != 9:
        raise ValueError(
            f"Expected 9 brands, found {len(results)}."
        )

    write_report(results, len(train), len(validation))

    print("\n========== BRAND-LEVEL VALIDATION ==========")
    print(results.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))

    print("\nTest set used: NO")
    print(f"CSV report: {CSV_REPORT}")
    print(f"Markdown report: {MD_REPORT}")


if __name__ == "__main__":
    main()

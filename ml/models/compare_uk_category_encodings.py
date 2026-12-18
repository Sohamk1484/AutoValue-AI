"""Compare categorical representations of vehicle identity."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from ml.models.run_uk_baselines import NUMERICAL_FEATURES


ROOT = Path(__file__).resolve().parents[2]
FEATURE_PATH = ROOT / "data/features/uk/uk_features.csv"
TARGET_PATH = ROOT / "data/features/uk/uk_targets.csv"
SPLIT_PATH = ROOT / "data/splits/uk/uk_split.csv"

CSV_REPORT = ROOT / "docs/uk_category_encoding_results.csv"
MD_REPORT = ROOT / "docs/uk_category_encoding_results.md"

CATEGORICAL_VARIANTS = {
    "Separate brand and model": [
        "brand", "model", "transmission", "fuel_type"
    ],
    "Combined brand_model": [
        "brand_model", "transmission", "fuel_type"
    ],
    "Brand plus brand_model": [
        "brand", "brand_model", "transmission", "fuel_type"
    ],
}


def load_data():
    splits = pd.read_csv(SPLIT_PATH)
    selected = splits[
        splits["split"].isin(["train", "validation"])
    ].copy()

    if selected["row_id"].duplicated().any():
        raise ValueError("Duplicate row IDs in split assignments.")

    train_groups = set(
        selected.loc[selected["split"] == "train", "group_id"]
    )
    validation_groups = set(
        selected.loc[selected["split"] == "validation", "group_id"]
    )

    if train_groups.intersection(validation_groups):
        raise ValueError("Group leakage detected.")

    feature_columns = [
        "row_id", "brand", "model", "brand_model",
        "transmission", "fuel_type",
        *NUMERICAL_FEATURES,
    ]

    features = pd.read_csv(
        FEATURE_PATH,
        usecols=feature_columns,
    )

    selected_ids = set(selected["row_id"])
    targets = pd.read_csv(TARGET_PATH)
    targets = targets[
        targets["row_id"].isin(selected_ids)
    ].copy()

    data = (
        selected.merge(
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
        raise ValueError("Unexpected row count after merging.")

    if data["price"].isna().any():
        raise ValueError("Missing target prices.")

    if data["brand_model"].isna().any():
        raise ValueError("Missing brand_model values.")

    train = data[data["split"] == "train"].copy()
    validation = data[data["split"] == "validation"].copy()

    return train, validation


def build_model(categorical_columns):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERICAL_FEATURES),
        ("categorical", categorical_pipeline, categorical_columns),
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=200,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )),
    ])


def calculate_metrics(actual, predicted):
    return {
        "MAE_gbp": float(mean_absolute_error(actual, predicted)),
        "RMSE_gbp": float(
            np.sqrt(mean_squared_error(actual, predicted))
        ),
        "R2": float(r2_score(actual, predicted)),
    }


def main():
    train, validation = load_data()
    results = []

    print(f"Training records: {len(train):,}")
    print(f"Validation records: {len(validation):,}")
    print("Test set loaded: NO")

    for name, categorical_columns in CATEGORICAL_VARIANTS.items():
        print(f"\nTraining variant: {name}")

        model_features = NUMERICAL_FEATURES + categorical_columns

        model = build_model(categorical_columns)
        model.fit(
            train[model_features],
            train["price"],
        )

        predictions = model.predict(
            validation[model_features]
        )

        metrics = calculate_metrics(
            validation["price"],
            predictions,
        )

        results.append({
            "variant": name,
            "categorical_features": ", ".join(categorical_columns),
            **metrics,
        })

        print(
            f"MAE: £{metrics['MAE_gbp']:,.2f} | "
            f"RMSE: £{metrics['RMSE_gbp']:,.2f} | "
            f"R²: {metrics['R2']:.4f}"
        )

    results_df = pd.DataFrame(results).sort_values(
        "MAE_gbp"
    )

    results_df.to_csv(CSV_REPORT, index=False)

    lines = [
        "# UK Vehicle Identity Feature Experiment",
        "",
        "## Experiment controls",
        "- Same training and validation partitions.",
        "- Same Random Forest settings: 200 trees, "
        "min_samples_leaf=2, random_state=42.",
        "- Same numerical features and preprocessing.",
        "- Only vehicle identity categorical representation changes.",
        "- Test partition was not loaded.",
        "",
        "## Results",
        "",
        "| Variant | MAE (£) | RMSE (£) | R² |",
        "|---|---:|---:|---:|",
    ]

    for row in results_df.itertuples(index=False):
        lines.append(
            f"| {row.variant} | £{row.MAE_gbp:,.2f} "
            f"| £{row.RMSE_gbp:,.2f} | {row.R2:.4f} |"
        )

    winner = results_df.iloc[0]

    lines += [
        "",
        "## Best validation result",
        f"- Variant: {winner['variant']}",
        f"- MAE: £{winner['MAE_gbp']:,.2f}",
        f"- RMSE: £{winner['RMSE_gbp']:,.2f}",
        f"- R²: {winner['R2']:.4f}",
        "",
        "## Interpretation",
        "- Lower MAE and RMSE indicate smaller prediction errors.",
        "- Higher R² indicates more validation price variation explained.",
        "- A validation winner is not automatically the final model.",
        "- Further checks are required before selecting a final model.",
        "- No test-set evaluation was performed.",
        "",
    ]

    MD_REPORT.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\n========== COMPARISON RESULTS ==========")
    print(results_df.to_string(index=False))

    print("\nTest set used: NO")
    print(f"CSV report: {CSV_REPORT}")
    print(f"Markdown report: {MD_REPORT}")


if __name__ == "__main__":
    main()

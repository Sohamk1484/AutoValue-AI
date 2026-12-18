"""Train and compare leakage-safe UK vehicle price baseline models."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[2]
FEATURE_PATH = ROOT / "data/features/uk/uk_features.csv"
TARGET_PATH = ROOT / "data/features/uk/uk_targets.csv"
SPLIT_PATH = ROOT / "data/splits/uk/uk_split.csv"
REPORT_PATH = ROOT / "docs/uk_baseline_results.md"

CATEGORICAL_FEATURES = [
    "brand",
    "model",
    "transmission",
    "fuel_type",
]

NUMERICAL_FEATURES = [
    "vehicle_age",
    "mileage",
    "engine_size",
    "tax",
    "mpg",
]

MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES


def load_training_validation_data():
    """Load only training and validation records, never test targets."""
    splits = pd.read_csv(SPLIT_PATH)

    if not {"row_id", "group_id", "split"}.issubset(splits.columns):
        raise ValueError("Split file has an invalid schema.")

    selected = splits[splits["split"].isin(["train", "validation"])].copy()

    if set(selected["split"].unique()) != {"train", "validation"}:
        raise ValueError("Training or validation partition is missing.")

    if selected["row_id"].duplicated().any():
        raise ValueError("Duplicate row IDs in selected splits.")

    feature_columns = ["row_id"] + MODEL_FEATURES
    features = pd.read_csv(FEATURE_PATH, usecols=feature_columns)

    # Load only target rows belonging to training and validation.
    selected_ids = set(selected["row_id"])
    targets = pd.read_csv(TARGET_PATH)
    targets = targets[targets["row_id"].isin(selected_ids)].copy()

    if targets["row_id"].duplicated().any():
        raise ValueError("Duplicate target row IDs.")

    data = selected.merge(
        features,
        on="row_id",
        how="left",
        validate="one_to_one",
    ).merge(
        targets,
        on="row_id",
        how="left",
        validate="one_to_one",
    )

    if len(data) != len(selected):
        raise ValueError("Some selected rows were lost during merging.")

    if data[MODEL_FEATURES].isna().all(axis=1).any():
        raise ValueError("Rows with entirely missing model features found.")

    if data["price"].isna().any() or (data["price"] <= 0).any():
        raise ValueError("Invalid target prices found.")

    if data[MODEL_FEATURES].isna().sum().sum() == 0:
        raise ValueError("Expected missing tax/MPG values were not found.")

    # Ensure groups cannot occur in both training and validation.
    train_groups = set(
        data.loc[data["split"] == "train", "group_id"]
    )
    validation_groups = set(
        data.loc[data["split"] == "validation", "group_id"]
    )

    if train_groups.intersection(validation_groups):
        raise ValueError("Group leakage between training and validation.")

    train = data[data["split"] == "train"].copy()
    validation = data[data["split"] == "validation"].copy()

    if train.empty or validation.empty:
        raise ValueError("Training or validation data is empty.")

    return train, validation


def build_preprocessor(scale_numeric):
    """Build preprocessing that is fitted only inside the training pipeline."""
    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median")),
    ]

    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(numeric_steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERICAL_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])


def calculate_metrics(actual, predicted):
    """Return regression metrics in the original GBP price scale."""
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    if len(actual) == 0 or len(actual) != len(predicted):
        raise ValueError("Actual and predicted values must have equal length.")

    if not np.isfinite(predicted).all():
        raise ValueError("Predictions contain non-finite values.")

    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)),
    }


def build_models():
    """Create baseline models with training-fitted preprocessing."""
    ridge = Pipeline([
        ("preprocessor", build_preprocessor(scale_numeric=True)),
        ("model", Ridge(alpha=10.0)),
    ])

    random_forest = Pipeline([
        ("preprocessor", build_preprocessor(scale_numeric=False)),
        ("model", RandomForestRegressor(
            n_estimators=200,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )),
    ])

    return {
        "Ridge Regression": ridge,
        "Random Forest": random_forest,
    }


def write_report(results, train, validation):
    lines = [
        "# UK Baseline Model Results",
        "",
        "## Experiment design",
        "- Market: UK (GBP).",
        "- Training and validation data only.",
        "- Test data was not loaded into the modelling dataset.",
        "- Group-aware split prevents shared vehicle-specification groups "
        "from crossing training and validation.",
        "- Imputation, encoding and scaling are fitted within training "
        "pipelines only.",
        "- No hyperparameter tuning was performed.",
        "",
        "## Dataset sizes",
        f"- Training records: {len(train):,}",
        f"- Validation records: {len(validation):,}",
        f"- Training groups: {train['group_id'].nunique():,}",
        f"- Validation groups: {validation['group_id'].nunique():,}",
        "",
        "## Model results",
        "",
        "| Model | MAE (GBP) | RMSE (GBP) | R² |",
        "|---|---:|---:|---:|",
    ]

    ordered = sorted(results.items(), key=lambda item: item[1]["MAE"])

    for name, metrics in ordered:
        lines.append(
            f"| {name} | £{metrics['MAE']:,.2f} "
            f"| £{metrics['RMSE']:,.2f} | {metrics['R2']:.4f} |"
        )

    lines += [
        "",
        "## Metric interpretation",
        "- MAE: average absolute prediction error in GBP; lower is better.",
        "- RMSE: penalizes larger prediction errors more heavily; lower is better.",
        "- R²: proportion of validation price variation explained by the model.",
        "",
        "## Limitations and next steps",
        "- These are initial baselines, not final model results.",
        "- Results are measured on one validation partition.",
        "- No test-set evaluation has been performed.",
        "- No model tuning or feature selection has been performed.",
        "- Further experiments must preserve group isolation and fit "
        "preprocessing on training data only.",
        "",
    ]

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main():
    print("Loading training and validation data...")
    train, validation = load_training_validation_data()

    X_train = train[MODEL_FEATURES]
    y_train = train["price"]
    X_validation = validation[MODEL_FEATURES]
    y_validation = validation["price"]

    results = {}

    print("\nEvaluating median-price baseline...")
    median_prediction = np.full(
        len(validation),
        y_train.median(),
        dtype=float,
    )
    results["Training Median Baseline"] = calculate_metrics(
        y_validation, median_prediction
    )

    for name, pipeline in build_models().items():
        print(f"\nTraining {name}...")
        pipeline.fit(X_train, y_train)

        print(f"Evaluating {name} on validation...")
        predictions = pipeline.predict(X_validation)
        results[name] = calculate_metrics(y_validation, predictions)

    write_report(results, train, validation)

    print("\n========== BASELINE RESULTS ==========")
    for name, metrics in sorted(
        results.items(), key=lambda item: item[1]["MAE"]
    ):
        print(f"\n{name}")
        print(f"  MAE:  £{metrics['MAE']:,.2f}")
        print(f"  RMSE: £{metrics['RMSE']:,.2f}")
        print(f"  R²:   {metrics['R2']:.4f}")

    print("\nTest set used: NO")
    print("Preprocessing fitted within training pipelines: YES")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()

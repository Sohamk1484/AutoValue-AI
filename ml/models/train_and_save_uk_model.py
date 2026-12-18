
"""Train, evaluate and save the final UK Extra Trees model."""

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import Pipeline

from ml.models.run_uk_baselines import (
    MODEL_FEATURES,
    build_preprocessor,
    calculate_metrics,
)


ROOT = Path(__file__).resolve().parents[2]

SPLIT_FILE = ROOT / "data/splits/uk/uk_split.csv"
FEATURES_FILE = ROOT / "data/features/uk/uk_features.csv"
TARGETS_FILE = ROOT / "data/features/uk/uk_targets.csv"

ARTIFACT_DIR = ROOT / "ml/artifacts"
ARTIFACT_FILE = ARTIFACT_DIR / "uk_extra_trees_pipeline.joblib"
METADATA_FILE = ARTIFACT_DIR / "uk_extra_trees_metadata.json"

CSV_REPORT = ROOT / "docs/uk_final_test_results.csv"
MD_REPORT = ROOT / "docs/uk_final_test_results.md"

MODEL_CONFIG = {
    "n_estimators": 200,
    "min_samples_leaf": 2,
    "max_features": 0.8,
    "max_depth": None,
    "random_state": 42,
    "n_jobs": -1,
}

EXPECTED_SPLITS = {"train", "validation", "test"}


def load_and_validate_data():
    """Load and validate UK features, targets and split assignments."""

    split = pd.read_csv(SPLIT_FILE)
    features = pd.read_csv(FEATURES_FILE)
    targets = pd.read_csv(TARGETS_FILE)

    required_split_columns = {"row_id", "group_id", "split"}
    required_feature_columns = {"row_id", *MODEL_FEATURES}
    required_target_columns = {"row_id", "price"}

    for name, dataframe, required in [
        ("Split", split, required_split_columns),
        ("Features", features, required_feature_columns),
        ("Targets", targets, required_target_columns),
    ]:
        missing = required - set(dataframe.columns)
        if missing:
            raise ValueError(
                f"{name} file is missing columns: {sorted(missing)}"
            )

        if dataframe["row_id"].duplicated().any():
            raise ValueError(f"{name} file contains duplicate row_id values.")

    if set(split["split"].unique()) != EXPECTED_SPLITS:
        raise ValueError(
            f"Unexpected split assignments: {sorted(split['split'].unique())}"
        )

    if set(split["row_id"]) != set(features["row_id"]):
        raise ValueError("Split and feature row IDs do not match.")

    if set(split["row_id"]) != set(targets["row_id"]):
        raise ValueError("Split and target row IDs do not match.")

    data = (
        split[["row_id", "group_id", "split"]]
        .merge(
            features[["row_id", *MODEL_FEATURES]],
            on="row_id",
            validate="one_to_one",
        )
        .merge(
            targets[["row_id", "price"]],
            on="row_id",
            validate="one_to_one",
        )
    )

    if data[MODEL_FEATURES].isna().all(axis=1).any():
        raise ValueError("Some vehicles have all model features missing.")

    if not np.isfinite(data["price"]).all():
        raise ValueError("Target prices contain non-finite values.")

    if (data["price"] <= 0).any():
        raise ValueError("Target prices contain non-positive values.")

    # Confirm that no vehicle group crosses dataset partitions.
    groups_by_split = {
        name: set(part["group_id"])
        for name, part in data.groupby("split")
    }

    split_names = sorted(groups_by_split)

    for i, first in enumerate(split_names):
        for second in split_names[i + 1:]:
            overlap = groups_by_split[first] & groups_by_split[second]

            if overlap:
                raise ValueError(
                    f"Group leakage detected between {first} and {second}."
                )

    return data


def build_model():
    """Build the selected Extra Trees pipeline."""

    estimator = ExtraTreesRegressor(**MODEL_CONFIG)

    return Pipeline([
        (
            "preprocessor",
            build_preprocessor(scale_numeric=False),
        ),
        ("model", estimator),
    ])


def main():
    """Evaluate once on test data and save the deployment pipeline."""

    print("Loading and validating UK datasets...")

    data = load_and_validate_data()

    train = data[data["split"] == "train"]
    validation = data[data["split"] == "validation"]
    test = data[data["split"] == "test"]

    print(f"Training records: {len(train):,}")
    print(f"Validation records: {len(validation):,}")
    print(f"Test records: {len(test):,}")
    print("Group leakage check: PASSED")

    # ---------------------------------------------------------
    # Stage 1: Final test evaluation using training data only.
    # ---------------------------------------------------------

    print("\nStage 1: Evaluating selected model on untouched test data.")

    X_train = train[MODEL_FEATURES]
    y_train = train["price"]

    X_test = test[MODEL_FEATURES]
    y_test = test["price"]

    evaluation_model = build_model()
    evaluation_model.fit(X_train, y_train)

    test_predictions = evaluation_model.predict(X_test)

    test_metrics = calculate_metrics(y_test, test_predictions)

    print("\nFinal test results:")
    print(f"MAE:  £{test_metrics['MAE']:,.2f}")
    print(f"RMSE: £{test_metrics['RMSE']:,.2f}")
    print(f"R²:   {test_metrics['R2']:.4f}")

    # Save test evaluation reports.
    CSV_REPORT.parent.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame([{
        "model": "Extra Trees",
        "evaluation_partition": "test",
        "training_records": len(train),
        "test_records": len(test),
        **test_metrics,
    }])

    results_df.to_csv(CSV_REPORT, index=False)

    report = [
        "# UK Extra Trees Final Test Evaluation",
        "",
        "## Experimental controls",
        "- Selected Extra Trees configuration was frozen before testing.",
        "- Evaluation model trained on the training partition only.",
        "- Test partition used for final evaluation only.",
        "- Same nine model features and preprocessing pipeline.",
        "- Group leakage checks passed.",
        "- Test records were not used for model fitting.",
        "",
        "## Test results",
        "",
        "| Metric | Result |",
        "|---|---:|",
        f"| MAE | £{test_metrics['MAE']:,.2f} |",
        f"| RMSE | £{test_metrics['RMSE']:,.2f} |",
        f"| R² | {test_metrics['R2']:.4f} |",
        "",
        "## Dataset sizes",
        f"- Training: {len(train):,}",
        f"- Validation: {len(validation):,}",
        f"- Test: {len(test):,}",
        "",
        "The test partition was not used for model selection.",
        "",
    ]

    MD_REPORT.write_text("\n".join(report), encoding="utf-8")

    # ---------------------------------------------------------
    # Stage 2: Train final deployment model on train + validation.
    # ---------------------------------------------------------

    print("\nStage 2: Training final deployment pipeline.")

    training_data = pd.concat(
        [train, validation],
        ignore_index=True,
    )

    X_final = training_data[MODEL_FEATURES]
    y_final = training_data["price"]

    final_model = build_model()
    final_model.fit(X_final, y_final)

    # Save the complete pipeline, including preprocessing.
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(final_model, ARTIFACT_FILE)

    metadata = {
        "artifact_version": "1.0.0",
        "model_name": "Extra Trees Regressor",
        "market": "UK",
        "currency": "GBP",
        "reference_year": 2020,
        "target": "price",
        "features": MODEL_FEATURES,
        "model_configuration": MODEL_CONFIG,
        "training_records": len(training_data),
        "training_partitions": ["train", "validation"],
        "test_records_used_for_training": 0,
        "test_evaluation_metrics": {
            key: float(value)
            for key, value in test_metrics.items()
        },
        "scikit_learn_version": sklearn.__version__,
        "joblib_version": joblib.__version__,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_file": str(ARTIFACT_FILE.relative_to(ROOT)),
    }

    METADATA_FILE.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    print("\n========== UK MODEL TRAINING COMPLETE ==========")
    print(f"Final training records: {len(training_data):,}")
    print(f"Test records used for training: 0")
    print(f"Model artifact: {ARTIFACT_FILE}")
    print(f"Model metadata: {METADATA_FILE}")
    print(f"Test CSV report: {CSV_REPORT}")
    print(f"Test Markdown report: {MD_REPORT}")


if __name__ == "__main__":
    main()

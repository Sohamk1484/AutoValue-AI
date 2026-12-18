
"""Evaluate selected Extra Trees configuration on UK validation data."""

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

REPORT_CSV = ROOT / "docs/uk_tuned_extra_trees_validation.csv"
REPORT_MD = ROOT / "docs/uk_tuned_extra_trees_validation.md"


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
        raise ValueError("Missing row IDs in selected partitions.")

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
        usecols=["row_id"] + MODEL_FEATURES,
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

    feature_ids = set(features["row_id"])

    if feature_ids != selected_ids:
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

    target_ids = set(targets["row_id"])

    if target_ids != selected_ids:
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
            "Training or validation prices contain non-finite values."
        )

    if (prices <= 0).any():
        raise ValueError(
            "Training and validation prices must be positive."
        )

    train = data[
        data["split"] == "train"
    ].copy()

    validation = data[
        data["split"] == "validation"
    ].copy()

    if train.empty or validation.empty:
        raise ValueError(
            "Training or validation data became empty after loading."
        )

    return train, validation


def main():
    """Fit the selected model and evaluate it on validation data."""

    train, validation = load_train_validation_data()

    X_train = train[MODEL_FEATURES]
    y_train = train["price"]

    X_validation = validation[MODEL_FEATURES]
    y_validation = validation["price"]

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

    print("Training records:", f"{len(train):,}")
    print("Validation records:", f"{len(validation):,}")
    print(
        "Training groups:",
        f"{train['group_id'].nunique():,}",
    )
    print(
        "Validation groups:",
        f"{validation['group_id'].nunique():,}",
    )
    print("Test partition loaded into modeling data: NO")

    model.fit(X_train, y_train)

    predictions = model.predict(X_validation)

    if not np.isfinite(predictions).all():
        raise ValueError(
            "Model generated non-finite validation predictions."
        )

    metrics = calculate_metrics(
        y_validation,
        predictions,
    )

    print("\n========== TUNED EXTRA TREES VALIDATION ==========")
    print(f"MAE: £{metrics['MAE']:,.2f}")
    print(f"RMSE: £{metrics['RMSE']:,.2f}")
    print(f"R²: {metrics['R2']:.4f}")

    baseline = {
        "model": "Original Random Forest",
        "MAE": 1199.437875,
        "RMSE": 1962.333931,
        "R2": 0.960312,
    }

    comparison = pd.DataFrame([
        baseline,
        {
            "model": "Tuned Extra Trees",
            **metrics,
        },
    ])

    comparison.to_csv(
        REPORT_CSV,
        index=False,
    )

    lines = [
        "# Tuned Extra Trees — Validation Evaluation",
        "",
        "## Configuration",
        "- 200 trees.",
        "- min_samples_leaf=2.",
        "- max_features=0.8.",
        "- max_depth=None.",
        "- random_state=42.",
        "- Training partition used for fitting.",
        "- Separate validation partition used for evaluation.",
        "- Test partition not loaded into modeling data.",
        "",
        "## Results",
        "",
        "| Model | MAE (£) | RMSE (£) | R² |",
        "|---|---:|---:|---:|",
    ]

    for row in comparison.itertuples(index=False):
        lines.append(
            f"| {row.model} | £{row.MAE:,.2f} "
            f"| £{row.RMSE:,.2f} | {row.R2:.4f} |"
        )

    lines += [
        "",
        "## Interpretation",
        "- This validation partition has been used in earlier experiments.",
        "- Results are useful for model comparison but are not an unbiased",
        "  estimate of final generalization performance.",
        "- The separate test partition remains untouched.",
        "",
    ]

    REPORT_MD.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\n========== MODEL COMPARISON ==========")
    print(comparison.to_string(index=False))

    print("\nTest partition used: NO")
    print(f"CSV report: {REPORT_CSV}")
    print(f"Markdown report: {REPORT_MD}")


if __name__ == "__main__":
    main()

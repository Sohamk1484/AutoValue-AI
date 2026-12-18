
"""Efficient group-aware Extra Trees tuning for UK vehicle prices."""

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from ml.models.run_uk_baselines import (
    MODEL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    ROOT,
)


FEATURE_PATH = ROOT / "data/features/uk/uk_features.csv"
TARGET_PATH = ROOT / "data/features/uk/uk_targets.csv"
SPLIT_PATH = ROOT / "data/splits/uk/uk_split.csv"

CSV_REPORT = ROOT / "docs/uk_extra_trees_cv_results.csv"
MD_REPORT = ROOT / "docs/uk_extra_trees_cv_results.md"


CONFIGURATIONS = [
    {"min_samples_leaf": 2, "max_features": 1.0, "max_depth": None},
    {"min_samples_leaf": 2, "max_features": 0.8, "max_depth": None},
    {"min_samples_leaf": 4, "max_features": 1.0, "max_depth": None},
    {"min_samples_leaf": 4, "max_features": 0.8, "max_depth": 30},
]


def load_training_data():
    """Load and validate features and targets for training IDs only."""

    splits = pd.read_csv(SPLIT_PATH)

    train_splits = splits.loc[
        splits["split"] == "train",
        ["row_id", "group_id"],
    ].copy()

    if train_splits.empty:
        raise ValueError("Training partition is empty.")

    if train_splits["row_id"].duplicated().any():
        raise ValueError("Duplicate training row IDs.")

    if train_splits["group_id"].isna().any():
        raise ValueError("Missing training group IDs.")

    training_ids = set(train_splits["row_id"])

    features = pd.read_csv(
        FEATURE_PATH,
        usecols=["row_id"] + MODEL_FEATURES,
    )

    features = features[
        features["row_id"].isin(training_ids)
    ].copy()

    if features["row_id"].duplicated().any():
        raise ValueError("Duplicate feature row IDs.")

    if len(features) != len(train_splits):
        raise ValueError(
            "Some training rows are missing feature records."
        )

    target_chunks = []

    for chunk in pd.read_csv(
        TARGET_PATH,
        usecols=["row_id", "price"],
        chunksize=10_000,
    ):
        selected = chunk[
            chunk["row_id"].isin(training_ids)
        ]

        if not selected.empty:
            target_chunks.append(selected)

    if not target_chunks:
        raise ValueError("No training targets were found.")

    targets = pd.concat(
        target_chunks,
        ignore_index=True,
    )

    if targets["row_id"].duplicated().any():
        raise ValueError("Duplicate training target row IDs.")

    if len(targets) != len(train_splits):
        raise ValueError(
            "Some training rows are missing target records."
        )

    data = (
        train_splits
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

    if len(data) != len(train_splits):
        raise ValueError("Training record count changed.")

    if set(data["row_id"]) != training_ids:
        raise ValueError(
            "Merged training row IDs do not match training split IDs."
        )

    if data[MODEL_FEATURES].isna().all(axis=1).any():
        raise ValueError("Entire feature rows are missing.")

    if data["price"].isna().any():
        raise ValueError("Missing training target values.")

    try:
        prices = data["price"].to_numpy(dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Training target prices must be numeric."
        ) from error

    if not np.isfinite(prices).all():
        raise ValueError(
            "Training target prices contain non-finite values."
        )

    if (prices <= 0).any():
        raise ValueError(
            "Training target prices must be positive."
        )

    return data


def build_pipeline(parameters):
    """Build an Extra Trees pipeline with fold-specific preprocessing."""

    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])

    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric, NUMERICAL_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])

    model = ExtraTreesRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        **parameters,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])


def main():
    """Run group-aware cross-validation on training records only."""

    data = load_training_data()

    X = data[MODEL_FEATURES]
    y = data["price"]
    groups = data["group_id"]

    if groups.nunique() < 3:
        raise ValueError(
            "At least three unique groups are required for GroupKFold."
        )

    cv = GroupKFold(n_splits=3)

    results = []

    print(f"Training records: {len(data):,}")
    print(f"Training groups: {groups.nunique():,}")
    print(f"Configurations: {len(CONFIGURATIONS)}")
    print("Folds: 3")
    print("Trees per model: 100")
    print("External validation used: NO")
    print("Test targets loaded into modeling data: NO")

    for config_number, parameters in enumerate(
        CONFIGURATIONS,
        start=1,
    ):
        fold_results = []

        print(
            f"\n========== CONFIGURATION "
            f"{config_number}/{len(CONFIGURATIONS)} =========="
        )

        print(parameters)

        for fold_number, (train_idx, val_idx) in enumerate(
            cv.split(X, y, groups),
            start=1,
        ):
            train_groups = set(groups.iloc[train_idx])
            val_groups = set(groups.iloc[val_idx])

            if train_groups.intersection(val_groups):
                raise ValueError(
                    f"Group leakage detected in fold {fold_number}."
                )

            pipeline = build_pipeline(parameters)

            X_fold_train = X.iloc[train_idx]
            y_fold_train = y.iloc[train_idx]

            X_fold_val = X.iloc[val_idx]
            y_fold_val = y.iloc[val_idx]

            pipeline.fit(
                X_fold_train,
                y_fold_train,
            )

            predictions = pipeline.predict(X_fold_val)

            if not np.isfinite(predictions).all():
                raise ValueError(
                    f"Non-finite predictions in fold {fold_number}."
                )

            mae = mean_absolute_error(
                y_fold_val,
                predictions,
            )

            rmse = mean_squared_error(
                y_fold_val,
                predictions,
            ) ** 0.5

            r2 = r2_score(
                y_fold_val,
                predictions,
            )

            fold_results.append({
                "fold": fold_number,
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2,
            })

            print(
                f"Fold {fold_number}/3 complete | "
                f"MAE: £{mae:,.2f} | "
                f"RMSE: £{rmse:,.2f} | "
                f"R²: {r2:.4f}"
            )

        fold_df = pd.DataFrame(fold_results)

        results.append({
            **parameters,
            "mean_mae_gbp": fold_df["MAE"].mean(),
            "std_mae_gbp": fold_df["MAE"].std(ddof=0),
            "mean_rmse_gbp": fold_df["RMSE"].mean(),
            "mean_r2": fold_df["R2"].mean(),
        })

        print(
            f"Configuration complete | "
            f"Mean MAE: £{fold_df['MAE'].mean():,.2f}"
        )

    results_df = pd.DataFrame(results).sort_values(
        ["mean_mae_gbp", "mean_rmse_gbp"]
    ).reset_index(drop=True)

    results_df.to_csv(
        CSV_REPORT,
        index=False,
    )

    best = results_df.iloc[0]

    lines = [
        "# UK Extra Trees — Efficient Group-Aware CV",
        "",
        "## Experimental design",
        "- Training partition only.",
        "- Three-fold GroupKFold.",
        "- Four predefined configurations.",
        "- 100 trees per model.",
        "- Preprocessing fitted independently in each fold.",
        "- Group isolation checked in every fold.",
        "- No external validation or test targets used.",
        "",
        "## Results",
        "",
        "| Rank | Leaf | Max features | Max depth | Mean MAE (£) | MAE std (£) | Mean RMSE (£) | Mean R² |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for rank, row in enumerate(
        results_df.itertuples(index=False),
        start=1,
    ):
        depth = (
            "None"
            if pd.isna(row.max_depth)
            else str(int(row.max_depth))
        )

        lines.append(
            f"| {rank} | {row.min_samples_leaf} "
            f"| {row.max_features} | {depth} "
            f"| £{row.mean_mae_gbp:,.2f} "
            f"| £{row.std_mae_gbp:,.2f} "
            f"| £{row.mean_rmse_gbp:,.2f} "
            f"| {row.mean_r2:.4f} |"
        )

    lines += [
        "",
        "## Selected configuration",
        f"- min_samples_leaf: {int(best['min_samples_leaf'])}",
        f"- max_features: {best['max_features']}",
        f"- max_depth: {best['max_depth']}",
        f"- Mean CV MAE: £{best['mean_mae_gbp']:,.2f}",
        f"- MAE standard deviation: £{best['std_mae_gbp']:,.2f}",
        f"- Mean CV RMSE: £{best['mean_rmse_gbp']:,.2f}",
        f"- Mean CV R²: {best['mean_r2']:.4f}",
        "",
        "## Limitations",
        "- Cross-validation is model-selection evidence, not final test performance.",
        "- The separate validation partition remains available for evaluation.",
        "- The final test partition remains untouched.",
        "",
    ]

    MD_REPORT.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\n========== FINAL CONFIGURATION RANKING ==========")
    print(results_df.to_string(index=False))

    print("\nTest partition used: NO")
    print(f"CSV report: {CSV_REPORT}")
    print(f"Markdown report: {MD_REPORT}")


if __name__ == "__main__":
    main()

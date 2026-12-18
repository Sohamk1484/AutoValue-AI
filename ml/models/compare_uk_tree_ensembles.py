"""Compare Random Forest and Extra Trees on UK vehicle prices."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.pipeline import Pipeline

from ml.models.run_uk_baselines import (
    MODEL_FEATURES,
    build_preprocessor,
    load_training_validation_data,
    calculate_metrics,
)


ROOT = Path(__file__).resolve().parents[2]
CSV_REPORT = ROOT / "docs/uk_tree_ensemble_results.csv"
MD_REPORT = ROOT / "docs/uk_tree_ensemble_results.md"


def build_models():
    return {
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=200,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
    }


def main():
    train, validation = load_training_validation_data()

    X_train = train[MODEL_FEATURES]
    y_train = train["price"]
    X_validation = validation[MODEL_FEATURES]
    y_validation = validation["price"]

    results = []

    print(f"Training records: {len(train):,}")
    print(f"Validation records: {len(validation):,}")
    print("Test set loaded: NO")

    for name, estimator in build_models().items():
        print(f"\nTraining {name}...")

        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            ("model", estimator),
        ])

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_validation)

        metrics = calculate_metrics(y_validation, predictions)

        results.append({
            "model": name,
            **metrics,
        })

        print(
            f"MAE: £{metrics['MAE']:,.2f} | "
            f"RMSE: £{metrics['RMSE']:,.2f} | "
            f"R²: {metrics['R2']:.4f}"
        )

    results_df = pd.DataFrame(results).sort_values("MAE")
    results_df.to_csv(CSV_REPORT, index=False)

    winner = results_df.iloc[0]

    lines = [
        "# UK Tree Ensemble Comparison",
        "",
        "## Experimental controls",
        "- Same training and validation partitions.",
        "- Same nine model features.",
        "- Same preprocessing pipeline.",
        "- 200 trees per model.",
        "- min_samples_leaf=2.",
        "- random_state=42.",
        "- Test partition was not loaded.",
        "",
        "## Results",
        "",
        "| Model | MAE (£) | RMSE (£) | R² |",
        "|---|---:|---:|---:|",
    ]

    for row in results_df.itertuples(index=False):
        lines.append(
            f"| {row.model} | £{row.MAE:,.2f} "
            f"| £{row.RMSE:,.2f} | {row.R2:.4f} |"
        )

    lines += [
        "",
        "## Best validation result",
        f"- Model: {winner['model']}",
        f"- MAE: £{winner['MAE']:,.2f}",
        f"- RMSE: £{winner['RMSE']:,.2f}",
        f"- R²: {winner['R2']:.4f}",
        "",
        "## Limitations",
        "- One fixed validation partition was used.",
        "- These results do not establish final test performance.",
        "- No hyperparameter tuning was performed.",
        "- Further robustness checks are required.",
        "",
    ]

    MD_REPORT.write_text("\n".join(lines), encoding="utf-8")

    print("\n========== TREE ENSEMBLE COMPARISON ==========")
    print(results_df.to_string(index=False))
    print("\nTest set used: NO")
    print(f"CSV report: {CSV_REPORT}")
    print(f"Markdown report: {MD_REPORT}")


if __name__ == "__main__":
    main()

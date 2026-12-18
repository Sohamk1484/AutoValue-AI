# AutoValue AI

**An AI-powered UK used-car valuation and market intelligence platform.**

AutoValue AI is a machine learning web application that estimates used-car prices using vehicle specifications and historical UK used-car listing data. It combines a trained machine learning pipeline, a FastAPI backend, and a React frontend to provide an interactive vehicle valuation experience.

## Project Overview

The platform is designed to help users:
- Estimate the market value of a used car.
- Evaluate vehicles using relevant specifications.
- Explore the relationship between vehicle characteristics and market prices.
- Understand model performance through documented evaluation results.

**Market:** United Kingdom
**Currency:** GBP (£)
**Machine Learning Model:** Extra Trees Regressor

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data Processing | pandas, NumPy |
| Machine Learning | scikit-learn |
| Backend | FastAPI |
| API Validation | Pydantic |
| Frontend | React, TypeScript |
| Frontend Build Tool | Vite |
| Model Persistence | joblib |
| Testing | pytest |

## Machine Learning

AutoValue AI uses an Extra Trees regression pipeline to estimate used-car prices.

The model uses vehicle attributes including:
- Brand
- Model
- Transmission
- Fuel type
- Vehicle age
- Mileage
- Engine size
- Road tax
- Miles per gallon (MPG)

The machine learning workflow includes:
1. Dataset inspection and validation.
2. Data cleaning and feature engineering.
3. Group-aware train, validation, and test splitting.
4. Baseline model development.
5. Model comparison and hyperparameter tuning.
6. Validation and final held-out test evaluation.
7. Saving the trained prediction pipeline for backend deployment.

The final deployment model is trained using the training and validation partitions. The test partition is kept separate for final performance evaluation.

## Model Performance

The recorded final Extra Trees results are:

| Metric | Validation | Test |
|---|---:|---:|
| MAE | £1,133.76 | £1,138.86 |
| RMSE | £1,855.98 | £1,924.69 |
| R² | 0.964498 | 0.9607 |

**Metric interpretation:**
- **MAE:** Average absolute difference between predicted and actual prices.
- **RMSE:** Penalises larger prediction errors more heavily.
- **R²:** Measures how much of the variation in vehicle prices is explained by the model.

These results are dataset evaluation metrics, not a guarantee that every individual valuation will be accurate.

## Dataset

The project contains UK used-car data covering nine brands:

- Audi
- BMW
- Ford
- Hyundai
- Mercedes-Benz
- Skoda
- Toyota
- Vauxhall
- Volkswagen

The project maintains separate raw, processed, feature, target, and split datasets.

Original source files and processed datasets are not included in the public repository unless their redistribution permissions allow it.

Refer to the documentation in `docs/` for dataset schemas, cleaning decisions, quality reports, and evaluation details.

## Application Architecture

```text
                  React + TypeScript
                         |
                         | HTTP Requests
                         v
                    FastAPI Backend
                         |
                         v
                Prediction Service
                         |
                         v
              Saved ML Pipeline
                         |
                         v
                 Price Prediction
                         |
                         v
                Results to Frontend
```

## Project Structure

```text
AutoValue-AI/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   ├── core/
│   │   ├── schemas/
│   │   └── services/
│   └── tests/
├── data/
│   ├── raw/
│   ├── processed/
│   ├── features/
│   └── splits/
├── docs/
│   ├── data_cleaning_decisions.md
│   ├── data_schema.md
│   ├── dataset_audit.md
│   ├── uk_data_quality_report.md
│   ├── uk_feature_engineering_report.md
│   ├── uk_split_report.md
│   ├── uk_baseline_results.md
│   ├── uk_extra_trees_cv_results.md
│   ├── uk_final_test_results.md
│   └── validation_report.md
├── frontend/
├── ml/
│   ├── features/
│   ├── models/
│   ├── splitting/
│   └── artifacts/
├── scripts/
├── tests/
├── requirements.txt
├── .env.example
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd AutoValue-AI
```

### 2. Set up Python environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure environment variables

```bash
cp .env.example .env
```

Update the values according to the project's actual configuration.

### 4. Start the backend

Run the FastAPI application using the actual application entry point and configuration in the project.

### 5. Start the frontend

```bash
cd frontend
npm install
npm run dev
```

Open the local URL printed by Vite in your terminal.

## Testing

The project includes automated tests for machine learning, data processing, model evaluation, and backend functionality.

Run the Python test suite from the project root:

```bash
pytest
```

Run frontend checks using the scripts defined in `frontend/package.json`.

## Documentation

Detailed technical reports are available in `docs/`, including:

- Dataset audits and overlap analysis.
- Data cleaning decisions.
- Feature engineering.
- Data splitting methodology.
- Baseline model results.
- Cross-validation and model tuning.
- Brand-level validation.
- Prediction error analysis.
- Final held-out test results.

## Limitations

- Predictions are estimates based on historical listing data, not guaranteed sale prices.
- Market prices can change with demand, location, condition, and other factors not necessarily represented in the model.
- Model performance can vary across brands, vehicle categories, and individual vehicles.
- The dataset represents the UK used-car market and should not be interpreted as a global valuation model.

## Project Status

The core machine learning pipeline, UK prediction backend, and frontend application have been developed.

The project is undergoing final integration, documentation, and release-readiness work.

## Disclaimer

AutoValue AI is an educational and portfolio machine learning project. Its estimates are provided for informational purposes and should not be treated as professional vehicle valuations or financial advice.

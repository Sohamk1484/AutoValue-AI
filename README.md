# AutoValue AI

### AI-Powered UK Used-Car Valuation & Market Intelligence Platform

**AutoValue AI** is an end-to-end machine learning application that estimates the market value of used cars in the United Kingdom using vehicle specifications and historical vehicle listing data.

Built with Python, Scikit-learn, FastAPI, React, and TypeScript, the platform combines machine learning, data engineering, REST API development, and full-stack deployment into one interactive application.

<p align="center">

[**Live Application**](https://auto-value-ai-theta.vercel.app/) · [**GitHub Repository**](https://github.com/Sohamk1484/AutoValue-AI) · [**Model Release**](https://github.com/Sohamk1484/AutoValue-AI/releases/tag/v1.0.0-model)

</p>

---

## Project Highlights

| Component | Details |
|---|---|
| Market | United Kingdom |
| Currency | GBP (£) |
| Processed Records | 108,539 |
| Vehicle Brands | 9 |
| Machine Learning Model | Extra Trees Regressor |
| Test MAE | £1,138.86 |
| Test RMSE | £1,924.69 |
| Test R² | 0.9607 |
| Backend | FastAPI |
| Frontend | React + TypeScript |
| Deployment | Vercel |

## Live Application

The application is publicly deployed and provides the following functionality:

### 1. Vehicle Price Prediction

Enter a vehicle's specifications to receive an estimated UK market valuation.

### 2. Vehicle Comparison

Compare two vehicles using the same trained machine learning model and examine the difference between their estimated values.

### 3. Market Intelligence

Explore information about the UK vehicle dataset, supported brands, and model evaluation performance.

### 4. Model Transparency

Review documented model performance, evaluation methodology, and project limitations.

**Live website:** https://auto-value-ai-theta.vercel.app/

---

## Technology Stack

| Area | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | pandas, NumPy |
| Machine Learning | Scikit-learn |
| Model | Extra Trees Regressor |
| Model Persistence | joblib |
| Backend Framework | FastAPI |
| API Validation | Pydantic |
| Frontend Framework | React |
| Frontend Language | TypeScript |
| Build Tool | Vite |
| Testing | pytest |
| Version Control | Git, GitHub |
| Deployment | Vercel |

---

## Machine Learning Pipeline

AutoValue AI uses an Extra Trees regression pipeline to estimate used-car prices based on historical UK vehicle listing data.

### Dataset Overview

The processed dataset contains **108,539 vehicle records** covering nine automotive brands:

- Audi
- BMW
- Ford
- Hyundai
- Mercedes-Benz
- Skoda
- Toyota
- Vauxhall
- Volkswagen

### Prediction Features

The model uses vehicle characteristics including:

- Brand
- Model
- Transmission
- Fuel type
- Vehicle age
- Mileage
- Engine size
- Annual road tax
- Fuel efficiency (MPG)

### Model Development Workflow

1. Dataset inspection and initial auditing.
2. Data cleaning and validation.
3. Handling invalid records and documenting data-quality issues.
4. Feature engineering and preparation.
5. Group-aware training, validation, and test splitting.
6. Baseline model development and comparison.
7. Hyperparameter tuning and cross-validation.
8. Independent held-out test evaluation.
9. Final model persistence and backend integration.

The final deployment model is trained using the training and validation partitions. The independent test partition remains separate for final performance evaluation.

---

## Model Performance

The final Extra Trees Regressor achieved the following results:

| Evaluation Metric | Validation | Independent Test |
|---|---:|---:|
| MAE | £1,133.76 | £1,138.86 |
| RMSE | £1,855.98 | £1,924.69 |
| R² | 0.964498 | 0.9607 |

### Understanding the Metrics

- **Mean Absolute Error (MAE):** Measures the average absolute difference between predicted and actual vehicle prices.
- **Root Mean Squared Error (RMSE):** Gives greater weight to larger prediction errors.
- **R² Score:** Measures how much variation in vehicle prices is explained by the model.

The independent test R² of 0.9607 indicates that the model explains approximately 96.07% of the variation in the held-out test data.

These are evaluation results on the project's dataset. They do not guarantee the same accuracy for every individual vehicle or future market conditions.

---

## Application Architecture

The application follows a frontend-backend architecture, with the trained machine learning pipeline integrated into the backend prediction service.

```text
                 USER
                   |
                   v
          REACT + TYPESCRIPT
                   |
                   | HTTP Requests
                   v
             FASTAPI BACKEND
                   |
                   v
          PREDICTION API ROUTER
                   |
                   v
          PREDICTION SERVICE
                   |
                   v
          EXTRA TREES PIPELINE
                   |
                   v
           PRICE PREDICTION
                   |
                   v
          RESPONSE TO FRONTEND
                   |
                   v
          RESULTS DISPLAYED
```

### Backend

The FastAPI backend handles:

- Vehicle prediction requests.
- Input validation using Pydantic.
- Loading and accessing the trained machine learning pipeline.
- Generating vehicle price estimates.
- Returning structured JSON responses.

### Frontend

The React and TypeScript frontend provides:

- Vehicle specification input forms.
- Individual vehicle price predictions.
- Side-by-side vehicle comparisons.
- Market intelligence information.
- Responsive application navigation.

### Model Deployment

The compressed trained model is published through a GitHub Release and loaded by the deployed backend service.

The original and compressed model artifacts are maintained separately.

---

## Repository Structure

```text
AutoValue-AI/
│
├── backend/
│   ├── app/
│   │   ├── api/
│   │   ├── core/
│   │   ├── schemas/
│   │   ├── services/
│   │   └── main.py
│   └── tests/
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── features/
│   └── splits/
│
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
│
├── frontend/
│   ├── src/
│   │   ├── pages/
│   │   ├── components/
│   │   └── assets/
│   ├── package.json
│   └── vercel.json
│
├── ml/
│   ├── features/
│   ├── models/
│   ├── splitting/
│   └── artifacts/
│
├── scripts/
├── tests/
├── requirements.txt
├── .env.example
└── README.md
```

---

## Installation and Local Setup

Follow these steps to run the application locally.

### Prerequisites

- Python
- Node.js and npm
- Git

### 1. Clone the repository

```bash
git clone https://github.com/Sohamk1484/AutoValue-AI.git

cd AutoValue-AI
```

### 2. Set up the Python environment

```bash
python -m venv .venv
```

Activate the environment.

**macOS / Linux:**

```bash
source .venv/bin/activate
```

**Windows:**

```bash
.venv\Scripts\activate
```

Install Python dependencies:

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Create a local environment file:

```bash
cp .env.example .env
```

Review `.env.example` and configure the required values according to the local backend configuration.

Never commit `.env` or private credentials to GitHub.

### 4. Start the backend

From the project root:

```bash
cd backend
```

Start FastAPI:

```bash
uvicorn app.main:app --reload
```

The backend will normally be available at:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

The backend requires access to the trained model artifact configured for the prediction service.

### 5. Start the frontend

Open another Terminal window and navigate to the project:

```bash
cd AutoValue-AI/frontend
```

Install dependencies:

```bash
npm install
```

Start the development server:

```bash
npm run dev
```

Open the local URL displayed by Vite.

### 6. Build the frontend for production

From the `frontend` directory:

```bash
npm run build
```

---

## Testing

### Python Tests

Run the Python test suite from the project root:

```bash
pytest
```

### Frontend Production Build

From the frontend directory:

```bash
npm run build
```

The frontend build runs the TypeScript build checks and generates optimized production assets.

---

## Technical Documentation

Detailed technical reports are maintained in the `docs/` directory.

These cover:

- Dataset auditing and quality checks.
- Data cleaning and validation decisions.
- Feature engineering.
- Training and evaluation splits.
- Baseline model comparisons.
- Extra Trees cross-validation.
- Hyperparameter tuning.
- Final held-out test performance.
- Prediction error analysis.

---

## Limitations

- Predictions are estimates based on historical UK used-car listing data.
- Actual selling prices may vary according to vehicle condition, location, demand, service history, and other factors.
- The model may perform differently across brands, models, and vehicle categories.
- Historical data cannot fully capture future changes in the used-car market.
- The application is designed for the UK market and GBP currency.

---

## Project Status

**Core application deployed and publicly accessible.**

Completed components:

- Data processing and validation.
- Machine learning model development and evaluation.
- Trained model persistence.
- FastAPI prediction backend.
- React and TypeScript frontend.
- Vehicle price prediction.
- Side-by-side vehicle comparison.
- Market intelligence interface.
- GitHub version control and Vercel deployment.

Further improvements include performance optimization, documentation refinement, and continued application testing.

---

## Disclaimer

AutoValue AI is an educational and portfolio machine learning project.

All vehicle valuations are estimates provided for informational purposes only. They are not guaranteed sale prices, professional vehicle appraisals, or a substitute for an independent vehicle inspection.

---

<p align="center">

**Built with Python, Machine Learning, FastAPI, React, and TypeScript.**

</p>
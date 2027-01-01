# 💳 Credit Risk Scoring System

<p align="center">

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-XGBoost-success)
![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-FF4B4B?logo=streamlit)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?logo=fastapi)
![MLflow](https://img.shields.io/badge/MLflow-Experiment_Tracking-0194E2?logo=mlflow)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-orange?logo=scikitlearn)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker)
![Tests](https://img.shields.io/badge/Tests-Pytest-0A9EDC?logo=pytest)
![Status](https://img.shields.io/badge/Project-Completed-brightgreen)

</p>

<p>
An end-to-end Machine Learning project that predicts the probability of loan default using the historical U.S. Lending Club loan dataset (2007–2018) and provides transparent lending recommendations through an interactive Streamlit application and a containerized REST API.
</p>

> **Learning Milestone:** This project marks my **first end-to-end Machine Learning project** and the **first machine learning model I independently trained and deployed**. It captures my complete journey of learning practical machine learning—from preprocessing a real-world financial dataset to building, evaluating, optimizing, and deploying a credit risk prediction system—and then turning the notebook work into a tracked, tested, containerized pipeline.

---

## 📌 Overview

Credit risk assessment is one of the most important tasks performed by financial institutions before approving a loan. Incorrect lending decisions can result in significant financial losses, making accurate default prediction essential.

This project develops a complete **Credit Risk Scoring System** capable of estimating the **Default Probability** of a borrower using historical Lending Club loan data. The model output is transformed into practical lending insights such as **Risk Score**, **Risk Tier**, **Loan Decision**, and **Recommended Interest Rate**. To better simulate real-world underwriting, the machine learning model is combined with predefined business rules before producing the final recommendation.

> **Note on the score:** The model is trained with class weighting (`scale_pos_weight`) to detect risky borrowers, so its output is a *model score*, not a calibrated probability. It is best read as a risk ranking: higher means riskier. See [Limitations](#️-limitations).

Unlike a simple classification project, this repository covers the complete machine learning lifecycle—from raw data preprocessing and exploratory analysis to model development, experiment tracking, testing, and deployment through a Streamlit application and a Dockerized API.

---

# ✨ Project Highlights

- 📊 Processed **2.26 million** Lending Club loan records with **145 original features**
- 🧹 Performed complete data cleaning, preprocessing, and feature engineering
- 📈 Conducted detailed Exploratory Data Analysis (EDA) to identify important credit risk indicators
- 🤖 Compared Logistic Regression and XGBoost models, tracked as **4 MLflow experiment runs**
- ⚙️ Tuned the final XGBoost model using **RandomizedSearchCV**
- 🎯 Optimized the classification threshold (**0.45**) to improve risky borrower detection
- 🔄 Automatically transformed **16 borrower inputs into 31 encoded model features** during prediction
- 🏦 Integrated machine learning predictions with rule-based underwriting policies
- 💻 Built an interactive Streamlit dashboard for real-time credit risk assessment
- 🔌 Exposed the model through a **FastAPI** service with input validation (`/predict`, `/health`) and **batch scoring** for CSV files
- 🧪 Added an automated **Pytest** suite for preprocessing, predictions, business rules, and the API
- 🐳 Packaged the API as a **Docker** image published on Docker Hub

---

# 🚀 Demo

## Live Deployments

| Component | Platform | Link |
|---|---|---|
| Credit Risk Dashboard | Streamlit Cloud | https://credit-risk-scoring-system1.streamlit.app/ |
| REST API | Render | https://credit-risk-api-4dcp.onrender.com |
| API Documentation | Swagger UI | https://credit-risk-api-4dcp.onrender.com/docs |

The FastAPI backend is containerized using Docker and deployed
on Render. It provides real-time credit risk predictions through
REST API endpoints.
---

# 🎯 Key Features

### Machine Learning

- Binary credit risk prediction
- Default probability (model score) estimation
- Tuned XGBoost classifier
- Threshold optimization
- Feature engineering and feature selection
- Experiment tracking with MLflow

### Interactive Dashboard

- Borrower information form
- Real-time prediction
- Default probability and risk score generation
- Risk tier classification
- Lending recommendation
- Suggested interest rate
- Interactive risk gauge
- Rule-based risk indicators ("Top Prediction Factors")
- Business rule alerts

### Serving and MLOps

- REST API with Pydantic input validation
- Batch scoring of borrower CSV files
- Automated tests
- Docker image for repeatable deployment

---

# 📊 Dataset

This project uses the **Lending Club Loan Dataset (2007–2018)**.

| Attribute | Value |
|-----------|-------|
| Source | Lending Club |
| Provider | Kaggle |
| Rows | **2,260,668** |
| Original Features | **145** |
| Domain | Consumer Lending |

The dataset contains borrower information, loan characteristics, repayment history, and credit-related attributes used to build a supervised machine learning model for credit risk prediction.

The raw file is not stored in this repository because of its size. Download it from Kaggle (link in [References](#-references)) and place it at `data/loan.csv`.

> A detailed description of the dataset and preprocessing steps is available in **docs/pipeline.md**.

---

# ⚙️ Machine Learning Pipeline

```
Raw Lending Club Dataset
↓
Data Cleaning
↓
Exploratory Data Analysis
↓
Feature Engineering
↓
Model Training (tracked with MLflow)
↓
Hyperparameter Tuning
↓
Threshold Selection
↓
Feature Selection
↓
Saved Model Artifacts
↓
Streamlit App / FastAPI Service
↓
Business Rule Evaluation
↓
Final Lending Recommendation
```

---

# 🧠 Model Development

The exploration in the notebooks led to a final comparison of four tracked experiment runs, all trained on the same 31 model features that the app uses:

| Run | Description | Deployable |
|-----|-------------|:---:|
| `logistic_regression_balanced` | Scaled logistic regression with balanced class weights (baseline) | No |
| `xgboost_default` | XGBoost with default settings, no class weighting | No |
| `xgboost_scale_pos_weight` | XGBoost with class weighting for the default/non-default imbalance | Yes |
| `xgboost_tuned` | XGBoost tuned with **RandomizedSearchCV** (20 iterations, 3-fold CV) | Yes |

The two baseline runs are reference points only. The decision thresholds were set for the class-weighted XGBoost scores, so only the class-weighted XGBoost runs are eligible for deployment. The deployable run with the highest test ROC-AUC is saved to `models/`.

---

# 🔬 Experiment Tracking (MLflow)

Every run logs its parameters, ROC-AUC, accuracy, precision, recall, and F1 (at the 0.45 threshold).

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open http://127.0.0.1:5000, select the runs, and click **Compare**.

<!-- Fill this table from the MLflow UI after running train.py on the real data -->

| Run | ROC-AUC | Recall @ 0.45 | Precision @ 0.45 | F1 @ 0.45 |
|-----|--------:|--------------:|-----------------:|----------:|
| logistic_regression_balanced | 0.676 | 0.716 | 0.275 | 0.397 |
| xgboost_default | 0.695 | 0.119 | 0.498 | 0.192 |
| xgboost_scale_pos_weight | 0.695 | 0.727 | 0.288 | 0.413 |
| xgboost_tuned | 0.697 | 0.735 | 0.287 | 0.413 |

---

# 📈 Model Performance

Final model: tuned XGBoost. Test-set results at different thresholds:

<!-- Update these after re-running train.py on the real data -->

| Threshold | Accuracy | Precision | Recall | F1 |
|:---:|---:|---:|---:|---:|
| 0.40 | 0.5173 | 0.2682 | 0.8123 | 0.4032 |
| **0.45 (selected)** | **0.5806** | **0.2870** | **0.7357** | **0.4131** |
| 0.50 | 0.6545 | 0.3161 | 0.6195 | 0.4186 |

ROC-AUC: **0.697**

## Why 0.45

Lowering the threshold from 0.50 to 0.45 catches about 10 more defaulters per 100 defaulters (recall 0.62 → 0.72) at the cost of more good applicants being flagged (precision 0.316 → 0.291). F1 is almost unchanged (0.419 → 0.415), so the trade favours detecting risky borrowers, which is usually the costlier mistake in lending.

## Decision Bands

| Model score | Decision |
|-------------|----------|
| < 0.45 | Approve |
| 0.45 – 0.75 | Manual Review |
| ≥ 0.75 | Reject |

**Reject cutoff (0.75).** Chosen from the precision / share-rejected table on the test set:

| Cutoff | Precision | Share rejected |
|--------|----------:|---------------:|
| 0.70 | 0.448 | 9.3% |
| 0.75 | 0.497 | 5.0% |
| 0.80 | 0.549 | 2.1% |

At 0.75, about half of auto-rejected applicants are actual defaulters, roughly 2.5× the base default rate (~20%). Lower cutoffs reject too many good borrowers, and higher ones reject too few applicants to matter.

---

# 🎯 Design Philosophy

This Credit Risk Scoring System is intentionally designed to **prioritize the detection of high-risk borrowers** rather than maximizing overall classification accuracy.

In credit lending, approving a borrower who later defaults (False Negative) is generally far more costly than incorrectly flagging a creditworthy borrower for additional review (False Positive). Therefore, the model was optimized to achieve a **higher recall**, enabling it to identify a larger proportion of potentially risky applicants.

To support this objective, the classification threshold was reduced from the default **0.50** to **0.45**, increasing the model's sensitivity to risky borrowers. While this results in lower precision and overall accuracy, it aligns more closely with practical lending scenarios where minimizing missed defaults is often a higher priority than minimizing false alarms.

This design choice reflects a business-oriented approach to credit risk assessment, balancing machine learning performance with the real-world cost of lending decisions.

---

# 📊 Streamlit Features

The deployed application provides an intuitive interface for evaluating a borrower's credit risk.

### Borrower Information

The application accepts **16 meaningful borrower inputs**:

- Loan Amount
- Annual Income
- Loan Term
- Employment Length
- Credit History Length
- Home Ownership
- Loan Purpose
- Debt-to-Income Ratio
- Credit Utilization
- Revolving Balance
- Open Accounts
- Mortgage Accounts
- Total Accounts
- Recent Delinquencies
- Credit Inquiries (last 6 months)
- Bankruptcy History

These inputs are automatically transformed into the **31 encoded features** expected by the trained XGBoost model.

## Prediction Output

For every applicant, the system generates:

- 📈 Default Probability (model score)
- 🎯 Risk Score (0–100)
- 🟢 Risk Tier
- 🏦 Lending Decision
- 💰 Recommended Interest Rate
- 📊 Risk Gauge
- 🔍 Top Prediction Factors (rule-based risk indicators)
- ⚠️ Business Rule Alerts

---

# 💼 Business Rule Engine

To better reflect real-world lending practices, the application combines machine learning predictions with predefined underwriting policies.

| Rule | Condition | Result |
|------|-----------|--------|
| Loan-to-Income | above 10 | Reject |
| Debt-to-Income | above 50 | Reject |
| Bankruptcy + delinquencies | bankruptcy and 2 or more delinquencies | Reject |
| Loan-to-Income | above 6 | Manual Review |
| Debt-to-Income | above 40 | Manual Review |
| Credit utilization | above 90% | Manual Review |
| Credit inquiries | 8 or more in 6 months | Manual Review |

Rules can only make a decision stricter: a Manual Review rule never overrides a model Reject. Whenever a policy is triggered, the application displays a business rule alert explaining the reason behind the recommendation.

This hybrid approach improves transparency and demonstrates how statistical models can be combined with domain-specific business logic.

---

# 🏗️ Architecture

```
            Streamlit app  (app.py)        FastAPI service  (api.py)
                    \                              /
                     \                            /
                      v                          v
        User inputs (16) ──► Input validation ──► Preprocessing & encoding (src/preprocessing.py)
                                                          │
                                                   31 model features
                                                          │
                                           XGBoost model (src/predictor.py)
                                                          │
                                        Default probability / risk score
                                                          │
                                  Decision bands + business rules (src/risk_logic.py)
                                                          │
                                              Final lending decision

        The API runs inside a Docker container (published on Docker Hub).
```

---

# ⚡ Getting Started

## Clone the Repository

```bash
git clone https://github.com/Bhumika2906/credit-risk-scoring-system.git
cd credit-risk-scoring-system
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

## Run the Streamlit Application

```bash
streamlit run app.py
```

The application will automatically open in your browser.

---

# 🏋️ Train the Model

The trained model files are included in `models/`, so training is optional. To retrain:

1. Download the dataset and save it as `data/loan.csv`.
2. Run:

```bash
python src/train.py
```

This cleans the data, runs the four MLflow experiments, selects the best deployable model, and saves these files to `models/`:

| File | Purpose |
|------|---------|
| `xgb_credit_risk_streamlit.pkl` | Trained model |
| `threshold.pkl` | Review threshold (0.45) |
| `selected_features.pkl` | The 31 model features, in order |
| `preprocessing_stats.json` | Training medians and modes used for imputation |

The data split uses `random_state=42` with a stratified 90/10 split, so results are reproducible.

---

# 🔌 REST API

The model is also served through a FastAPI application.

```bash
pip install -r requirements-api.txt
uvicorn api:app --reload
```

Interactive docs: http://127.0.0.1:8000/docs

### Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Check API health |
| POST | `/predict` | Generate a credit risk prediction |

Requests are validated with Pydantic. Missing or invalid fields return **HTTP 422** with a clear error message.

<!-- Match this response to what api.py actually returns -->

### Example Response

```json
{
  "default_probability": 44.4,
  "risk_score": 44,
  "risk_tier": "Low Risk",
  "decision": "Approve",
  "recommended_interest_rate": "8% - 12%",
  "business_rule_triggered": false
}
```

---

# 📦 Batch Scoring

Score a whole CSV of borrowers at once:

```bash
python batch_score.py data/sample_input.csv outputs/batch_predictions.csv
```

The input CSV needs these columns: `term, open_acc, dti_effective, revol_util, loan_amnt, annual_inc, delinq_2yrs, inq_last_6mths, bankruptcy_history, credit_history_years, emp_length, mort_acc, total_acc, revol_bal_all, home_ownership, purpose`.

`data/sample_input.csv` contains 8 made-up borrowers, ranging from low to high risk. The output file adds `default_probability`, `risk_score`, `risk_tier`, `decision`, `recommended_interest_rate`, and the business rule columns. Output files are not stored in the repository.

---

# 🧪 Automated Testing

The project includes an automated test suite using **Pytest**.

| Test File | What It Tests |
|---|---|
| `test_preprocessing.py` | Verifies that 16 borrower inputs are transformed into exactly 31 numeric model features, without missing values. |
| `test_predictor.py` | Checks single and batch borrower predictions and ensures probabilities remain between 0 and 1. |
| `test_risk_logic.py` | Validates risk classification, lending decisions, and business-rule triggers. |
| `test_api.py` | Tests the API health endpoint and verifies that invalid or incomplete requests return HTTP 422. |

Run the complete test suite from the project root:

```bash
pip install pytest
python -m pytest tests/ -v
```

The tests load the files in `models/`, so make sure that folder is present (it is included in the repository).

---

# 🐳 Docker Deployment

The FastAPI application is containerized with Docker, so it runs the same way on any machine without installing dependencies manually.

### Docker Hub Image

```bash
docker pull bhumika2906/risk-scoring
```

### Run the Container

```bash
docker run --rm -p 8888:8000 bhumika2906/risk-scoring
```

The API will be available at:

- **API Base URL:** http://localhost:8888
- **Swagger UI:** http://localhost:8888/docs

Quick check:

```bash
curl http://localhost:8888/health
```

### Example Request

```bash
curl -X POST http://localhost:8888/predict \
  -H "Content-Type: application/json" \
  -d '{"term": "36 months", "open_acc": 10, "dti_effective": 18.0, "revol_util": 45.0,
       "loan_amnt": 15000, "annual_inc": 65000, "delinq_2yrs": 0, "inq_last_6mths": 1,
       "bankruptcy_history": "No", "credit_history_years": 9.0, "emp_length": "5 years",
       "mort_acc": 1, "total_acc": 18, "revol_bal_all": 12000,
       "home_ownership": "Rent", "purpose": "Debt Consolidation"}'
```

### Build the Image Locally

```bash
docker build -t bhumika2906/risk-scoring .
```

---

## 🔄 CI/CD Automation — GitHub Actions

The project integrates an automated Continuous Integration (CI)
pipeline using GitHub Actions to ensure code reliability,
automated testing, and successful Docker builds.

### Automated Workflow

The workflow is triggered on every push to the `main` branch
and every pull request targeting `main`.

The pipeline automatically performs:

- Repository checkout
- Python 3.13 environment setup
- Dependency installation
- Automated testing using pytest
- Docker image build validation
- Workflow success/failure reporting

### Workflow Validation

- All automated tests passed successfully.
- Docker image build completed successfully.
- Intentional failure detection was tested and verified.
- Cross-platform dependency compatibility was addressed.

**Workflow Configuration:** `.github/workflows/ci.yml`

This automation improves code reliability, reduces manual
validation efforts, and prepares the project for future
Continuous Deployment (CD).

# ⚠️ Limitations

- **Scores are not calibrated probabilities.** Class weighting raises every score, so the percentage shown is a risk ranking, not a literal chance of default.
- **Thresholds were chosen on the test set.** The reported numbers are therefore slightly optimistic. A separate validation split would be cleaner.
- **Random train/test split.** Loans from different years are mixed, so the model has not been tested on a future time period.
- **Moderate ranking power.** ROC-AUC is about 0.70, so a large share of applicants (around 45%) land in Manual Review.
- **Rule-based risk indicators.** The "Top Prediction Factors" bars are hand-written indicators, not the model's feature importances. SHAP would make them model-based.
- **Demo only.** This is a learning project and not suitable for real lending decisions.

---

# 📄 Documentation

| Document | Description |
|----------|-------------|
| **README.md** | Project overview and quick start |
| **docs/pipeline.md** | Complete project workflow and implementation details |

The pipeline documentation includes:

- Data Cleaning
- Exploratory Data Analysis
- Feature Engineering
- Model Development
- Threshold Optimization
- Feature Selection
- Streamlit Architecture
- Business Rules
- Limitations
- Future Improvements

---

# 🛠️ Technology Stack

| Category | Technologies |
|----------|--------------|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-Learn, XGBoost |
| Model Serialization | Joblib |
| Experiment Tracking | MLflow |
| Web Frameworks | Streamlit, FastAPI |
| API Server | Uvicorn |
| Testing | Pytest |
| Containerization | Docker, Docker Hub |
| Version Control | Git, GitHub |

---

# 📂 Repository Structure

```
credit-risk-scoring-system/
│
├── app.py                          # Streamlit application
├── api.py                          # FastAPI service
├── batch_score.py                  # Batch scoring for CSV files
├── Dockerfile
├── .dockerignore
├── requirements.txt
├── requirements-api.txt
├── README.md
│
├── data/
│   └── sample_input.csv            # Sample borrowers for batch scoring
│
├── docs/
│   ├── pipeline.md                 # Complete project documentation
│   └── images/                     # Screenshots
│
├── models/
│   ├── xgb_credit_risk_streamlit.pkl
│   ├── selected_features.pkl
│   ├── threshold.pkl
│   └── preprocessing_stats.json
│
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_EDA.ipynb
│   ├── 03_Encoding.ipynb
│   ├── 04_Baseline_model.ipynb
│   ├── 05_feature_eng.ipynb
│   ├── 06_Trained_Model.ipynb
│   └── Streamlit_proj_model.ipynb
│
├── src/
│   ├── train.py                    # Training script with MLflow tracking
│   ├── predictor.py
│   ├── preprocessing.py
│   └── risk_logic.py
│
└── tests/
    ├── test_preprocessing.py
    ├── test_predictor.py
    ├── test_risk_logic.py
    └── test_api.py
```

Not stored in the repository: `data/loan.csv`, `mlflow.db`, `mlruns/`, and batch output files.

---

# 📌 Key Results

✔ Successfully developed an end-to-end machine learning pipeline for credit risk prediction.

✔ Processed over **2.26 million** historical lending records.

✔ Reduced deployment complexity to **16 user-friendly inputs**, automatically encoded into **31 model features**.

✔ Improved risky borrower detection by selecting an optimized **0.45 classification threshold** (recall 0.72).

✔ Tracked and compared **4 model runs** with MLflow.

✔ Combined machine learning predictions with business rules to simulate a realistic lending workflow.

✔ Delivered the model as a Streamlit app, a validated REST API, a batch scorer, and a tested Docker image.

---

# 🚀 Future Improvements

Potential enhancements include:

- CI/CD pipeline with GitHub Actions (automatic tests and Docker builds)
- Cloud deployment of the API
- Request logging and drift monitoring
- Scheduled retraining with model comparison before promotion
- SHAP-based model explainability
- Probability calibration
- Threshold selection on a validation split
- Time-based train/test split
- Automated feature selection
- Real-time credit bureau integration
- Loan repayment simulator
- PDF credit assessment reports

---

# 📚 References

### Dataset

Lending Club Loan Dataset (2007–2018)

https://www.kaggle.com/datasets/adarshsng/lending-club-loan-data-csv

### Documentation

- Scikit-Learn
- XGBoost
- Streamlit
- Plotly
- MLflow
- FastAPI
- Pytest
- Docker

---

# 🤝 Contributing

Contributions, suggestions, and feedback are welcome.

If you identify any issues or have ideas for improving the project, feel free to open an issue or submit a pull request.

---

# 👩‍💻 Author

**Bhumika**

B.Tech Computer Science Student

GitHub: **https://github.com/Bhumika2906**

---

## ⭐ If you found this project interesting, consider giving it a star!
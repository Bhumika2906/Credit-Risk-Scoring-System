# 💳 Credit Risk Scoring System

<p align="center">

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-XGBoost-success)
![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-FF4B4B?logo=streamlit)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-orange?logo=scikitlearn)
![Status](https://img.shields.io/badge/Project-Completed-brightgreen)

</p>

<p>
An end-to-end Machine Learning project that predicts the probability of loan default using historical U.S. Lending Club loan dataset (2007–2015) and provides explainable lending recommendations through an interactive Streamlit application.

> **Learning Milestone:** This project marks my **first end-to-end Machine Learning project** and the **first machine learning model I independently trained and deployed**. It captures my complete journey of learning practical machine learning—from preprocessing a real-world financial dataset to building, evaluating, optimizing, and deploying a credit risk prediction system.
</p>

---

## 📌 Overview

Credit risk assessment is one of the most important tasks performed by financial institutions before approving a loan. Incorrect lending decisions can result in significant financial losses, making accurate default prediction essential.

This project develops a complete **Credit Risk Scoring System** capable of estimating the **Probability of Default (PD)** using historical Lending Club loan data. The predicted probability is further transformed into practical lending insights such as **Risk Score**, **Risk Tier**, **Loan Decision**, and **Recommended Interest Rate**. To better simulate real-world underwriting, the machine learning model is combined with predefined business rules before producing the final recommendation.

Unlike a simple classification project, this repository covers the complete machine learning lifecycle—from raw data preprocessing and exploratory analysis to model development, optimization, and deployment through an interactive Streamlit application.

---

# ✨ Project Highlights

- 📊 Processed **2.26 million** Lending Club loan records with **145 original features**
- 🧹 Performed complete data cleaning, preprocessing, and feature engineering
- 📈 Conducted detailed Exploratory Data Analysis (EDA) to identify important credit risk indicators
- 🤖 Compared multiple machine learning models including Logistic Regression and XGBoost
- ⚙️ Tuned the final XGBoost model using **RandomizedSearchCV**
- 🎯 Optimized the classification threshold (**0.45**) to improve risky borrower detection
- 📉 Reduced deployment complexity from **53 engineered features** to **16 user-friendly borrower inputs**
- 🔄 Automatically transformed **16 inputs into 31 encoded model features** during prediction
- 🏦 Integrated machine learning predictions with rule-based underwriting policies
- 💻 Built an interactive Streamlit dashboard for real-time credit risk assessment

---

# 🚀 Demo

**Live Demo**

```
https://credit-risk-scoring-system1.streamlit.app
```

---

# 🎯 Key Features

### Machine Learning

- Binary credit risk prediction
- Probability of Default estimation
- Tuned XGBoost classifier
- Threshold optimization
- Feature engineering
- Feature selection

### Interactive Dashboard

- Borrower information form
- Real-time prediction
- Risk score generation
- Risk tier classification
- Lending recommendation
- Suggested interest rate
- Interactive risk gauge
- Top prediction factors
- Business rule alerts

---

# 📊 Dataset

This project uses the **Lending Club Loan Dataset (2007–2015)**.

| Attribute | Value |
|-----------|-------|
| Source | Lending Club |
| Provider | Kaggle |
| Rows | **2,260,668** |
| Original Features | **145** |
| Domain | Consumer Lending |

The dataset contains borrower information, loan characteristics, repayment history, and credit-related attributes used to build a supervised machine learning model for credit risk prediction.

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
Model Training
↓
Hyperparameter Tuning
↓
Threshold Optimization
↓
Feature Selection
↓
Streamlit Deployment
↓
Business Rule Evaluation
↓
Final Lending Recommendation

```

---

# 🧠 Model Development

Several supervised learning models were explored during development.

The final comparison focused primarily on:

| Model | Purpose |
|---------|----------|
| Logistic Regression (Balanced) | Baseline Model |
| XGBoost Classifier | Final Production Model |

The XGBoost model demonstrated the strongest overall predictive performance and was selected for deployment after hyperparameter tuning using **RandomizedSearchCV**.

---

# 📈 Model Performance

## Logistic Regression (Balanced)

| Metric | Score |
|---------|---------:|
| Accuracy | 0.6616 |
| Precision | 0.3240 |
| Recall | 0.6312 |
| F1 Score | 0.4282 |
| ROC-AUC | 0.7085 |

---

## Tuned XGBoost

### Default Threshold

| Metric | Score |
|---------|---------:|
| Accuracy | 0.6667 |
| Precision | 0.3284 |
| Recall | 0.6316 |
| F1 Score | 0.4321 |
| ROC-AUC | **0.7113** |

---

### Final Operating Threshold (0.45)

| Metric | Score |
|---------|---------:|
| Accuracy | 0.6095 |
| Precision | 0.3021 |
| Recall | **0.7217** |
| F1 Score | 0.4259 |

The threshold was intentionally lowered from **0.50 to 0.45** to improve the detection of risky borrowers, prioritizing higher recall—a common objective in credit risk applications where missing a potential defaulter is often more costly than incorrectly flagging a safe borrower.

## Decision Bands

| Model score | Decision |
|-------------|----------|
| < 0.45 | Approve |
| 0.45 – 0.75 | Manual Review |
| ≥ 0.75 | Reject |

**Review threshold (0.45).** Lowering the threshold from 0.50 to 0.45 catches about
10 more defaulters per 100 defaulters (recall 0.62 → 0.72) at the cost of more good
applicants being flagged (precision 0.316 → 0.291). F1 is almost unchanged
(0.419 → 0.415), so this trade favours detecting risky borrowers.

**Reject cutoff (0.75).** Chosen from the precision / share-rejected table on the test set:

| Cutoff | Precision | Share rejected |
|--------|----------:|---------------:|
| 0.70 | 0.448 | 9.3% |
| 0.75 | 0.497 | 5.0% |
| 0.80 | 0.549 | 2.1% |

At 0.75, about half of auto-rejected applicants are actual defaulters, roughly 2.5×
the base default rate (~20%). Lower cutoffs reject too many good borrowers, and higher
ones reject too few applicants to matter.

**Note.** Model scores are not calibrated probabilities because the model was trained
with `scale_pos_weight`. They are used as risk scores, and the cutoffs above are
score cutoffs, not default percentages. A large share of applicants (about 45%) fall into
Manual Review, which reflects the model's moderate ranking power (ROC-AUC 0.697).

---

# 🎯 Design Philosophy

This Credit Risk Scoring System is intentionally designed to **prioritize the detection of high-risk borrowers** rather than maximizing overall classification accuracy.

In credit lending, approving a borrower who later defaults (False Negative) is generally far more costly than incorrectly flagging a creditworthy borrower for additional review (False Positive). Therefore, the model was optimized to achieve a **higher recall**, enabling it to identify a larger proportion of potentially risky applicants.

To support this objective, the classification threshold was reduced from the default **0.50** to **0.45**, increasing the model's sensitivity to risky borrowers. While this results in a lower precision and overall accuracy, it aligns more closely with practical lending scenarios where minimizing missed defaults is often a higher priority than minimizing false alarms.

This design choice reflects a business-oriented approach to credit risk assessment, balancing machine learning performance with the real-world cost of lending decisions.

---

# 🏗️ Deployment Architecture

```

User Inputs (16)
↓
Input Validation
↓
Preprocessing
↓
Encoding
↓
31 Model Features
↓
XGBoost Prediction
↓
Default Probability
↓
Risk Score
↓
Business Rule Evaluation
↓
Final Lending Decision

```

---

# 📄 Documentation

This repository contains detailed documentation covering the complete development process.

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
| Web Framework | Streamlit |
| Version Control | Git, GitHub |

---

# 📂 Repository Structure

```
credit-risk-scoring-system/
│
├── app.py                        # Streamlit application
├── requirements.txt
├── README.md
│
├── docs/
│   └── pipeline.md               # Complete project documentation
│
├── models/
│   ├── xgb_credit_risk_streamlit.pkl
│   └── selected_features.pkl
|   |__ threshold.pkl
│
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_EDA.ipynb
│   ├── 03_Encoding.ipynb
|   ├── 04_Baseline_model.ipynb
|   ├── 05_feature_eng.ipynb
|   ├── 06_Trained_Model.ipynb
│   └── Streamlit_proj_model.ipynb
│
├── src/
│   ├── predictor.py
│   ├── preprocessing.py
│   └── risk_logic.py
│

```

---

# 📊 Streamlit Features

The deployed application provides an intuitive interface for evaluating a borrower's credit risk.

### Borrower Information

The application accepts **16 meaningful borrower inputs**, including:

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
- Credit Inquiries
- Bankruptcy History

These inputs are automatically transformed into the **31 encoded features** expected by the trained XGBoost model.

---

## Prediction Output

For every applicant, the system generates:

- 📈 Default Probability
- 🎯 Risk Score (0–100)
- 🟢 Risk Tier
- 🏦 Lending Decision
- 💰 Recommended Interest Rate
- 📊 Risk Gauge
- 🔍 Top Prediction Factors
- ⚠️ Business Rule Alerts

---

# 💼 Business Rule Engine

To better reflect real-world lending practices, the application combines machine learning predictions with predefined underwriting policies.

Example policy checks include:

- Loan-to-Income Ratio
- Debt-to-Income Ratio
- Credit Utilization
- Bankruptcy History
- Recent Delinquencies
- Multiple Credit Inquiries

Whenever a policy is triggered, the application displays a business rule alert explaining the reason behind the lending recommendation.

This hybrid approach improves transparency and demonstrates how statistical models can be combined with domain-specific business logic.

---

# 📌 Key Results

✔ Successfully developed an end-to-end machine learning pipeline for credit risk prediction.

✔ Processed over **2.26 million** historical lending records.

✔ Reduced deployment complexity from **53 engineered features** to **16 user-friendly inputs** without sacrificing usability.

✔ Improved risky borrower detection by selecting an optimized **0.45 classification threshold**.

✔ Combined machine learning predictions with business rules to simulate a realistic lending workflow.

✔ Built a complete Streamlit application capable of generating explainable lending recommendations in real time.

---

# 📖 Detailed Documentation

For readers interested in the complete technical implementation, please refer to:

📄 **docs/pipeline.md**

The document covers:

- Data Cleaning
- Missing Value Treatment
- Exploratory Data Analysis
- Feature Engineering
- Model Development
- Hyperparameter Tuning
- Threshold Optimization
- Feature Selection
- Streamlit Pipeline
- Business Rule Design
- Limitations
- Future Improvements

---

# 🚀 Future Improvements

Potential enhancements include:

- SHAP-based model explainability
- Probability calibration
- REST API deployment
- Docker containerization
- Cloud deployment
- Automated feature selection
- Real-time credit bureau integration
- Loan repayment simulator
- PDF credit assessment reports

---
# 📚 References

### Dataset

Lending Club Loan Dataset (2007–2015)

https://www.kaggle.com/datasets/adarshsng/lending-club-loan-data-csv

### Documentation

- Scikit-Learn
- XGBoost
- Streamlit
- Plotly

---

# 👩‍💻 Author

**Bhumika**

B.Tech Computer Science Student

GitHub: **https://github.com/Bhumika2906**

---

## ⭐ If you found this project interesting, consider giving it a star!

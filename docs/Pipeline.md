# 💳 Credit Risk Scoring System

<p align="center">

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-FF4B4B?logo=streamlit)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-success)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange?logo=scikitlearn)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

</p>

<p align="center">

An end-to-end Machine Learning project that predicts the probability of loan default using historical Lending Club loan data and provides an explainable lending recommendation through an interactive Streamlit application.

</p>

---

# 📑 Table of Contents

- [💳 Credit Risk Scoring System](#-credit-risk-scoring-system)
- [📑 Table of Contents](#-table-of-contents)
- [📖 Project Overview](#-project-overview)
- [❓ Problem Statement](#-problem-statement)
- [🎯 Project Objectives](#-project-objectives)
- [🔄 Project Workflow](#-project-workflow)
- [📊 Dataset Description](#-dataset-description)
  - [Dataset Summary](#dataset-summary)
- [📂 Repository Structure](#-repository-structure)
- [🛠 Technology Stack](#-technology-stack)
    - [Programming Language](#programming-language)
    - [Machine Learning](#machine-learning)
    - [Data Processing](#data-processing)
    - [Visualization](#visualization)
    - [Deployment](#deployment)
    - [Model Serialization](#model-serialization)
- [⭐ Key Features](#-key-features)
    - [Machine Learning](#machine-learning-1)
    - [Data Analysis](#data-analysis)
    - [Streamlit Application](#streamlit-application)
- [🧹 Data Cleaning \& Preprocessing](#-data-cleaning--preprocessing)
  - [Data Cleaning Workflow](#data-cleaning-workflow)
  - [Major Data Cleaning Steps](#major-data-cleaning-steps)
    - [1. Feature Selection](#1-feature-selection)
    - [2. Missing Value Analysis](#2-missing-value-analysis)
    - [3. Data Type Conversion](#3-data-type-conversion)
    - [4. Handling Categorical Variables](#4-handling-categorical-variables)
    - [5. Target Variable Preparation](#5-target-variable-preparation)
    - [6. Data Leakage Prevention](#6-data-leakage-prevention)
- [📈 Exploratory Data Analysis (EDA)](#-exploratory-data-analysis-eda)
- [Key Observations](#key-observations)
  - [Target Distribution](#target-distribution)
  - [Application Type](#application-type)
  - [Home Ownership](#home-ownership)
  - [Employment Length](#employment-length)
  - [Loan Purpose](#loan-purpose)
  - [Verification Status](#verification-status)
  - [Loan Term](#loan-term)
- [Numerical Feature Analysis](#numerical-feature-analysis)
    - [Annual Income](#annual-income)
    - [Debt-to-Income Ratio (DTI)](#debt-to-income-ratio-dti)
    - [Average Current Balance](#average-current-balance)
    - [Total Current Balance](#total-current-balance)
    - [Revolving Balance](#revolving-balance)
- [Relationship Between Features and Loan Risk](#relationship-between-features-and-loan-risk)
    - [Interest Rate](#interest-rate)
    - [Loan Amount](#loan-amount)
    - [Current Balances](#current-balances)
- [Correlation Analysis](#correlation-analysis)
- [EDA Summary](#eda-summary)
- [⚙️ Feature Engineering](#️-feature-engineering)
- [🤖 Model Development](#-model-development)
- [Model Building Workflow](#model-building-workflow)
- [Train-Test Split](#train-test-split)
- [Models Evaluated](#models-evaluated)
- [Logistic Regression (Balanced)](#logistic-regression-balanced)
    - [Performance](#performance)
- [XGBoost Classifier](#xgboost-classifier)
- [Hyperparameter Tuning](#hyperparameter-tuning)
- [Final Tuned XGBoost Performance](#final-tuned-xgboost-performance)
- [Threshold Optimization](#threshold-optimization)
- [Final Performance (Threshold = 0.45)](#final-performance-threshold--045)
- [Why XGBoost Was Selected](#why-xgboost-was-selected)
- [Feature Importance](#feature-importance)
- [Feature Reduction](#feature-reduction)
- [Final Prediction Pipeline](#final-prediction-pipeline)
- [Model Output](#model-output)
- [Business Rule Layer](#business-rule-layer)
- [🖥️ Streamlit Web Application](#️-streamlit-web-application)
- [Application Workflow](#application-workflow)
- [Applicant Information](#applicant-information)
- [Dashboard Outputs](#dashboard-outputs)
  - [1. Default Probability](#1-default-probability)
  - [2. Risk Score](#2-risk-score)
  - [3. Risk Tier](#3-risk-tier)
  - [4. Lending Decision](#4-lending-decision)
  - [5. Recommended Interest Rate](#5-recommended-interest-rate)
  - [6. Risk Score Gauge](#6-risk-score-gauge)
  - [7. Top Prediction Factors](#7-top-prediction-factors)
  - [8. Business Rule Alert](#8-business-rule-alert)
- [📈 Results](#-results)
    - [Final Model](#final-model)
    - [Performance](#performance-1)
- [⚠ Limitations](#-limitations)
- [🚀 Future Improvements](#-future-improvements)
    - [Explainable AI](#explainable-ai)
    - [Machine Learning](#machine-learning-2)
    - [Application](#application)
    - [Data](#data)
- [📸 Application Preview](#-application-preview)
    - [Home Screen](#home-screen)
    - [Prediction Dashboard](#prediction-dashboard)
- [⚙ Installation](#-installation)
- [📦 Requirements](#-requirements)
- [📚 References](#-references)
    - [Dataset](#dataset)
    - [Libraries](#libraries)
- [🙋 Author](#-author)
- [⭐ Acknowledgements](#-acknowledgements)
  - [If you found this project helpful, consider giving it a ⭐ on GitHub!](#if-you-found-this-project-helpful-consider-giving-it-a--on-github)

---

# 📖 Project Overview

Credit institutions evaluate thousands of loan applications every day. Making these decisions manually is time-consuming and often inconsistent.

The objective of this project is to develop an intelligent **Credit Risk Scoring System** capable of estimating the probability that a borrower will default on a loan using historical lending data.

Rather than simply predicting whether a borrower is "good" or "bad", the system estimates the **Probability of Default (PD)** and transforms that prediction into practical business outputs including:

- Default Probability
- Risk Score
- Risk Tier
- Lending Decision
- Recommended Interest Rate
- Business Rule Alerts

The project combines **Machine Learning** with **real-world underwriting policies**, making the final decision more aligned with how lending institutions typically evaluate loan applications.

---

# ❓ Problem Statement

Financial institutions must evaluate whether an applicant is likely to repay a loan.

Poor lending decisions can lead to:

- Increased loan defaults
- Financial losses
- Higher operational costs
- Reduced profitability

Traditional manual assessment becomes difficult as the number of applications grows.

This project aims to automate that process by using historical Lending Club loan data to estimate the applicant's default risk while still allowing predefined business policies to influence the final lending recommendation.

---

# 🎯 Project Objectives

The primary objectives of this project are:

- Build a machine learning model capable of predicting loan default risk.
- Perform complete data preprocessing and feature engineering.
- Compare multiple machine learning models.
- Select the best performing model based on evaluation metrics.
- Optimize the classification threshold for better business performance.
- Develop an interactive Streamlit application for real-time prediction.
- Incorporate business rules alongside machine learning predictions.
- Provide explainable lending recommendations.

---

# 🔄 Project Workflow

```
                    Lending Club Dataset
                             │
                             ▼
                   Data Cleaning & Preprocessing
                             │
                             ▼
                 Exploratory Data Analysis (EDA)
                             │
                             ▼
                   Feature Engineering
                             │
                             ▼
                 Model Training & Evaluation
                             │
                             ▼
                Threshold Optimization (0.45)
                             │
                             ▼
               Best XGBoost Classification Model
                             │
                             ▼
        Feature Selection (53 Features → 16 User Inputs)
                             │
                             ▼
                Streamlit User Interface
                             │
                             ▼
                    Input Preprocessing
              (16 Inputs → 31 Model Features)
                             │
                             ▼
                Default Probability Prediction
                             │
                             ▼
               Risk Score & Risk Tier Generation
                             │
                             ▼
              Business Rule Evaluation Layer
                             │
                             ▼
               Final Lending Recommendation
```

---

# 📊 Dataset Description

This project uses the **Lending Club Loan Dataset (2007–2015)**.

**Dataset Source**

https://www.kaggle.com/datasets/adarshsng/lending-club-loan-data-csv

The Lending Club is a peer-to-peer lending company based in the United States that connects borrowers with investors.

The dataset contains detailed historical loan information including:

- Borrower financial information
- Credit history
- Loan characteristics
- Verification details
- Payment records
- Current loan status

The objective is to learn patterns associated with borrowers who successfully repay loans and those who eventually default.

---

## Dataset Summary

| Attribute | Value |
|------------|------|
| Dataset | Lending Club Loan Dataset |
| Time Period | 2007 – 2015 |
| Rows | **2,260,668** |
| Original Features | **145** |
| Source | Kaggle |

The repository also contains the **LCDataDictionary.xlsx** file provided with the dataset, which explains every feature present in the raw data.

More detailed information regarding individual columns, missing values, and feature descriptions can be found in the corresponding data cleaning notebook.

---

# 📂 Repository Structure

```text
credit-risk-scoring-system/
│
├── app.py                        # Streamlit application
│
├── models/
│   ├── xgb_credit_risk_streamlit.pkl
│   └── selected_features.pkl
│
├── notebooks/
│   ├── Data_Cleaning.ipynb
│   ├── EDA.ipynb
│   ├── Trained_Model.ipynb
│   └── Feature_Selection.ipynb
│
├── src/
│   ├── predictor.py
│   ├── preprocessing.py
│   └── risk_logic.py
│
├── requirements.txt
└── README.md
```

---

# 🛠 Technology Stack

### Programming Language

- Python

### Machine Learning

- Scikit-Learn
- XGBoost

### Data Processing

- Pandas
- NumPy

### Visualization

- Matplotlib
- Seaborn
- Plotly

### Deployment

- Streamlit

### Model Serialization

- Joblib

---

# ⭐ Key Features

### Machine Learning

- End-to-end credit risk prediction pipeline
- XGBoost based classification model
- Threshold optimization
- Probability-based prediction
- Feature engineering
- Feature selection

### Data Analysis

- Complete data cleaning pipeline
- Exploratory Data Analysis
- Numerical & categorical analysis
- Correlation analysis
- Feature importance analysis

### Streamlit Application

- Interactive borrower information form
- Real-time prediction
- Default probability estimation
- Risk score generation
- Risk tier classification
- Recommended interest rate
- Lending decision
- Business rule validation
- Prediction factor visualization
- Interactive risk gauge

---

> **Note:**  
> The project documentation follows the complete development workflow. Detailed implementation of each stage—including preprocessing, feature engineering, exploratory data analysis, model training, and feature selection—is available in the respective notebooks within this repository.

# 🧹 Data Cleaning & Preprocessing

The raw Lending Club dataset contains over **2.26 million loan records** and **145 features** collected between **2007 and 2015**. Since the dataset was originally designed for operational lending rather than machine learning, it required extensive preprocessing before model development.

The complete preprocessing pipeline is documented in the **Data Cleaning Notebook**. This section provides a high-level overview of the major steps performed.

---

## Data Cleaning Workflow

```
Raw Lending Club Dataset
          │
          ▼
Feature Selection
          │
          ▼
Missing Value Analysis
          │
          ▼
Handling Null Values
          │
          ▼
Data Type Conversion
          │
          ▼
Removing Data Leakage Features
          │
          ▼
Encoding Categorical Features
          │
          ▼
Feature Engineering
          │
          ▼
Final Modeling Dataset
```

---

## Major Data Cleaning Steps

### 1. Feature Selection

The original dataset contains **145 features**, many of which were:

- Administrative variables
- Post-loan information
- Internal Lending Club fields
- Features with extremely high missing values
- Highly redundant variables

These were carefully reviewed before deciding which variables should be retained for modeling.

---

### 2. Missing Value Analysis

A detailed missing-value analysis was performed for every feature.

Different strategies were applied depending on the nature of the variable.

Examples include:

- Removing features with excessive missing values
- Median imputation for numerical variables
- Mode imputation for categorical variables
- Creating indicator variables where missing values carried useful information

The detailed implementation is available in the Data Cleaning notebook.

---

### 3. Data Type Conversion

Several columns required conversion into machine-learning-friendly formats.

Examples include:

- Employment length
- Credit history
- Loan term
- Date-based variables

These were transformed into numerical representations suitable for model training.

---

### 4. Handling Categorical Variables

Categorical variables were converted into numerical features using appropriate encoding techniques.

Important variables included:

- Home Ownership
- Loan Purpose
- Verification Status
- Application Type

One-hot encoding was applied where appropriate while maintaining consistency between training and deployment.

---

### 5. Target Variable Preparation

The original dataset contains multiple loan statuses such as:

- Fully Paid
- Charged Off
- Current
- Late
- Default
- Grace Period

For binary classification, these were grouped into meaningful categories.

| Original Status | Group |
|-----------------|-------|
| Fully Paid | Good |
| Charged Off | Risky |
| Default | Risky |

Loans still in progress were excluded from model training because their final repayment outcome was unknown.

---

### 6. Data Leakage Prevention

Special attention was given to preventing **data leakage**.

Several variables available only **after loan approval** were intentionally excluded because they would not be available during a real loan application.

Examples include:

- Internal Lending Club grades
- Expected default rate
- Post-loan payment information
- Loan servicing variables

This ensures the trained model can realistically predict risk using only information available at the time of application.

---

# 📈 Exploratory Data Analysis (EDA)

After completing the preprocessing stage, Exploratory Data Analysis (EDA) was performed to better understand borrower characteristics, identify relationships between variables, and explore patterns associated with loan default.

The objective of EDA was not only visualization, but also to guide feature selection and model development.

The detailed visualizations and analysis are available in the **EDA Notebook**.

---

# Key Observations

## Target Distribution

The target variable is **imbalanced**, with significantly more good loans than risky loans.

This imbalance influenced several later modeling decisions, including:

- Evaluation metric selection
- Threshold optimization
- Model comparison

---

## Application Type

- Nearly all loans belong to **Individual** borrowers.
- Approximately **200,000** risky loans were observed within this category.
- Joint applications represent only a small portion of the dataset.

---

## Home Ownership

Home ownership shows meaningful differences across loan outcomes.

Observations include:

- **Rent** borrowers contribute the highest number of risky loans.
- **Mortgage** borrowers account for the largest number of good loans.
- **Own** loans appear less frequently.
- "Any" and "Other" categories are almost negligible.

---

## Employment Length

Borrowers with **10+ years** of employment form the largest group in the dataset.

This category contains the highest number of both:

- Good loans
- Risky loans

indicating that employment length alone is insufficient to determine loan quality.

---

## Loan Purpose

The most common loan purposes are:

- Debt Consolidation
- Credit Card

Debt consolidation dominates the dataset and also contributes the largest number of risky loans due to its high overall frequency.

---

## Verification Status

Source Verified is the most common verification category.

Good and in-progress loans are also highest within this group.

---

## Loan Term

The majority of loans have a **36-month** repayment period.

Compared with 60-month loans:

- Higher number of good loans
- Higher number of risky loans

This primarily reflects the greater popularity of 36-month loans rather than indicating greater risk by itself.

---

# Numerical Feature Analysis

Several important numerical variables were explored individually.

### Annual Income

Annual income contains several extremely large values.

These observations appear to be legitimate rather than data errors and were therefore retained.

Because the distribution is highly right-skewed, logarithmic transformation was used for visualization.

---

### Debt-to-Income Ratio (DTI)

Most borrowers have DTI values between **10% and 30%**.

Only a small number of applicants exhibit extremely high DTI values.

---

### Average Current Balance

Most borrowers maintain relatively small average current balances.

---

### Total Current Balance

A few borrowers possess exceptionally high balances, creating noticeable outliers.

---

### Revolving Balance

The majority of borrowers maintain relatively low revolving balances, while a limited number exhibit extremely large values.

---

# Relationship Between Features and Loan Risk

Several important relationships were observed.

### Interest Rate

Among all numerical variables explored, **Interest Rate** displayed the strongest relationship with loan status.

Riskier borrowers generally received higher interest rates.

Since interest rate is determined after underwriting, it was not used as a predictor in the deployed Streamlit application.

---

### Loan Amount

Loan amount exhibits only a weak positive relationship with loan risk.

Although larger loans appear slightly riskier, loan amount alone does not provide sufficient predictive power.

---

### Current Balances

Variables such as:

- Average Current Balance
- Total Current Balance
- Revolving Balance

do not individually separate good and risky loans clearly, but remain useful when combined with other borrower characteristics.

---

# Correlation Analysis

A correlation heatmap was used to examine relationships among numerical variables.

The analysis indicated:

- Some features exhibit moderate correlation.
- Most variables are only weakly correlated.
- Loan default cannot be explained by any single variable.

Instead, borrower risk results from the interaction of multiple financial characteristics.

---

# EDA Summary

The exploratory analysis provided several important insights:

- The dataset is imbalanced.
- Some variables show meaningful relationships with loan default.
- Many features individually possess limited predictive power.
- Credit risk is influenced by a combination of borrower characteristics rather than one dominant variable.

These findings directly informed the feature engineering process and guided the development of the final machine learning model.

---

# ⚙️ Feature Engineering

Feature engineering was performed to improve model performance while maintaining interpretability.

Several existing variables were transformed into more informative representations.

Examples include:

- Credit history duration
- Employment length conversion
- Effective debt-to-income ratio
- Aggregated revolving balance
- Missing value indicators
- Numerical transformations

The complete implementation and justification for each engineered feature can be found in the Feature Engineering section of the notebooks.

These engineered variables significantly improved the predictive capability of the final model compared with using only the raw dataset.

# 🤖 Model Development

After completing data preprocessing and exploratory data analysis, the cleaned dataset was used to train multiple supervised machine learning models for binary credit risk classification.

The objective was to predict whether an applicant belongs to the **Good Loan** or **Risky Loan** category based solely on the information available at the time of loan application.

---

# Model Building Workflow

```
Clean Dataset
      │
      ▼
Train-Test Split
      │
      ▼
Feature Engineering
      │
      ▼
Baseline Models
      │
      ▼
Hyperparameter Tuning
      │
      ▼
Model Comparison
      │
      ▼
Threshold Optimization
      │
      ▼
Final XGBoost Model
```

---

# Train-Test Split

The cleaned dataset was divided into training and testing sets before preprocessing to prevent data leakage.

The training set was used for:

- Model training
- Hyperparameter tuning
- Feature engineering

The testing set remained completely unseen until final evaluation.

---

# Models Evaluated

Multiple classification algorithms were explored during model development.

The final comparison focused primarily on:

| Model | Purpose |
|---------|----------|
| Logistic Regression (Balanced) | Baseline Interpretable Model |
| XGBoost Classifier | Final Production Model |

The Logistic Regression model provided a strong baseline and demonstrated that the selected features contained useful predictive information.

However, the XGBoost model consistently achieved better predictive performance and was therefore selected for deployment.

---

# Logistic Regression (Balanced)

The Logistic Regression model was trained using balanced class weights to address the inherent class imbalance present in the dataset.

### Performance

| Metric | Score |
|----------|--------|
| Accuracy | **0.6616** |
| Precision | **0.3240** |
| Recall | **0.6312** |
| F1 Score | **0.4282** |
| ROC-AUC | **0.7085** |

Although Logistic Regression performed reasonably well, it reached a performance ceiling due to its linear nature.

---

# XGBoost Classifier

To improve predictive performance, an XGBoost classifier was trained.

Unlike Logistic Regression, XGBoost can capture:

- Non-linear relationships
- Feature interactions
- Complex decision boundaries

making it well suited for structured financial datasets.

---

# Hyperparameter Tuning

Randomized Search Cross Validation (**RandomizedSearchCV**) was performed to identify better hyperparameter combinations.

This process searched across multiple parameter combinations while balancing computational cost and predictive performance.

The tuned XGBoost model outperformed the baseline model and became the final production model.

---

# Final Tuned XGBoost Performance

Using the default classification threshold:

| Metric | Score |
|----------|--------|
| Accuracy | **0.6667** |
| Precision | **0.3284** |
| Recall | **0.6316** |
| F1 Score | **0.4321** |
| ROC-AUC | **0.7113** |

The tuned XGBoost model achieved the highest overall performance among the evaluated models.

---

# Threshold Optimization

Machine learning classifiers typically use a probability threshold of **0.50** to convert probabilities into class labels.

However, in credit risk prediction, maximizing overall accuracy is often less important than correctly identifying risky borrowers.

To improve recall while maintaining acceptable precision, several probability thresholds were evaluated.

Thresholds explored included:

- 0.35
- 0.40
- **0.45**
- 0.50
- 0.55

After evaluating the trade-offs between precision and recall, **0.45** was selected as the final operating threshold.

---

# Final Performance (Threshold = 0.45)

| Metric | Score |
|----------|--------|
| Accuracy | **0.6095** |
| Precision | **0.3021** |
| Recall | **0.7217** |
| F1 Score | **0.4259** |

Although overall accuracy decreased slightly, the model successfully identified a much larger proportion of risky borrowers.

For lending applications, this trade-off is generally preferable because failing to detect a risky borrower is typically more costly than incorrectly flagging a safe applicant.

---

# Why XGBoost Was Selected

The final XGBoost model was selected because it demonstrated:

- Highest overall predictive capability
- Better handling of non-linear relationships
- Improved recall for risky borrowers
- Strong ROC-AUC performance
- Better suitability for structured tabular data

For these reasons, XGBoost became the production model used within the Streamlit application.

---

# Feature Importance

XGBoost provides feature importance scores indicating which variables contribute most to prediction.

The most influential features included:

- Loan Term
- Home Ownership
- Credit Inquiries
- Debt-to-Income Ratio
- Loan Purpose
- Mortgage Accounts
- Delinquencies
- Annual Income
- Loan Amount
- Credit History Length

These insights guided the design of the final Streamlit application.

---

# Feature Reduction

The original trained model used **53 engineered features**.

While this produced the best predictive performance, requiring users to manually enter over fifty variables would significantly reduce usability.

To improve the user experience, the deployed application was redesigned.

The process followed was:

```
53 Model Features
        │
Feature Importance Analysis
        │
Domain Knowledge
        │
        ▼
16 User Input Features
        │
Preprocessing
        │
One-Hot Encoding
        │
        ▼
31 Model Features
```

Instead of asking users for all engineered variables, the application now requests only **16 meaningful borrower inputs**.

These inputs are automatically transformed into the **31 encoded features** expected by the deployed XGBoost model.

This approach preserves prediction quality while providing a significantly simpler user experience.

---

# Final Prediction Pipeline

The deployed prediction system follows the workflow below.

```
User Inputs (16)
        │
        ▼
Input Validation
        │
        ▼
Preprocessing
        │
        ├── Category Encoding
        ├── Feature Engineering
        └── Feature Alignment
        │
        ▼
31 Model Features
        │
        ▼
XGBoost Prediction
        │
        ▼
Probability of Default
        │
        ▼
Risk Score
        │
        ▼
Risk Tier
        │
        ▼
Business Rule Evaluation
        │
        ▼
Final Lending Recommendation
```

---

# Model Output

Rather than producing only a binary prediction, the application converts the model output into business-friendly information.

The deployed system generates:

- Probability of Default
- Risk Score (0–100)
- Risk Tier
- Lending Decision
- Recommended Interest Rate
- Business Rule Alerts

This makes the prediction easier to understand for both technical and non-technical users.

---

# Business Rule Layer

While the machine learning model estimates the probability of default, financial institutions also rely on predefined underwriting policies before approving a loan.

To better simulate real-world lending decisions, a business rule layer was incorporated into the application.

Examples include:

- Excessive Loan-to-Income Ratio
- High Debt-to-Income Ratio
- Bankruptcy with Multiple Delinquencies
- Very High Credit Utilization
- Excessive Recent Credit Inquiries

Whenever one or more predefined policies are triggered, the application displays an informative policy alert explaining why additional review or rejection may be necessary.

This hybrid approach combines statistical prediction with practical lending policies, making the final recommendation more realistic.

# 🖥️ Streamlit Web Application

To make the trained machine learning model accessible and easy to use, an interactive **Streamlit** web application was developed.

Instead of requiring users to provide dozens of engineered features, the application collects only the most meaningful borrower information and automatically performs preprocessing before generating predictions.

The objective was to create a clean, intuitive, and informative interface that closely resembles a simplified credit underwriting dashboard.

---

# Application Workflow

```
Borrower Information
          │
          ▼
Input Validation
          │
          ▼
Feature Encoding
          │
          ▼
Feature Alignment
          │
          ▼
XGBoost Prediction
          │
          ▼
Probability of Default
          │
          ▼
Risk Score Generation
          │
          ▼
Business Rule Evaluation
          │
          ▼
Final Lending Recommendation
```

---

# Applicant Information

The application collects **16 borrower attributes**, chosen from the original model based on feature importance, domain relevance, and usability.

These inputs include:

| Feature | Description |
|----------|-------------|
| Loan Term | Loan repayment period |
| Open Accounts | Number of active credit accounts |
| Debt-to-Income Ratio | Effective debt burden |
| Mortgage Accounts | Number of mortgage accounts |
| Revolving Utilization | Credit utilization percentage |
| Loan Amount | Requested loan amount |
| Annual Income | Borrower's annual income |
| Total Accounts | Total credit accounts |
| Past Due Payments | Delinquencies during the last two years |
| Credit Inquiries | Recent hard credit inquiries |
| Bankruptcy History | Public bankruptcy record |
| Credit History Length | Credit history duration |
| Employment Length | Years of employment |
| Revolving Balance | Outstanding revolving credit balance |
| Home Ownership | Housing status |
| Loan Purpose | Purpose of borrowing |

---

# Dashboard Outputs

After prediction, the application generates several business-friendly outputs.

## 1. Default Probability

Displays the predicted probability that the borrower may default on the loan.

Example:

```
Probability of Default
18.38%
```

---

## 2. Risk Score

The predicted probability is transformed into a simple **0–100 risk score** for easier interpretation.

Higher values indicate greater estimated credit risk.

---

## 3. Risk Tier

Applicants are categorized into one of three risk levels:

| Risk Score | Tier |
|------------|------|
| 0 – 33 | Low Risk |
| 34 – 66 | Medium Risk |
| 67 – 100 | High Risk |

---

## 4. Lending Decision

Based on both the machine learning prediction and business policy evaluation, the application recommends one of the following:

- ✅ Approve
- ⚠ Manual Review
- ❌ Reject

---

## 5. Recommended Interest Rate

Applicants are also provided with an indicative lending interest rate based on their estimated risk category.

| Decision | Suggested APR |
|------------|--------------|
| Low Risk | 8% – 12% |
| Manual Review | 13% – 20% |
| Reject | Not Recommended |

These ranges are intended as realistic examples based on common personal lending practices and should not be interpreted as official banking rates.

---

## 6. Risk Score Gauge

A dynamic gauge visualizes the applicant's overall risk score.

Color coding:

🟢 Low Risk

🟡 Medium Risk

🔴 High Risk

This provides a quick visual summary of the predicted risk level.

---

## 7. Top Prediction Factors

The dashboard highlights the major borrower characteristics contributing to the overall assessment.

Examples include:

- Loan Amount
- Annual Income
- Home Ownership
- Loan Term
- Credit Inquiries

These factors provide users with an intuitive explanation of the prediction.

---

## 8. Business Rule Alert

Machine learning predictions alone are not always sufficient for lending decisions.

To better reflect real-world underwriting, predefined lending policies are evaluated after prediction.

Whenever one or more rules are triggered, an alert is displayed explaining why additional review or rejection may be required.

Example:

```
⚠ Business Rule Triggered

This application triggered one or more predefined lending
policies during the credit risk assessment.
The final lending decision considers both the machine
learning prediction and business policy evaluation.

Reason:
Loan-to-Income ratio exceeds the maximum lending policy.
```

This improves transparency while demonstrating how machine learning and business rules can complement one another.

---

# 📈 Results

The final deployed model successfully predicts the probability of loan default while providing explainable lending recommendations.

### Final Model

- Model: Tuned XGBoost Classifier
- Hyperparameter Optimization: RandomizedSearchCV
- Classification Threshold: **0.45**

### Performance

| Metric | Score |
|----------|--------|
| Accuracy | **0.6095** |
| Precision | **0.3021** |
| Recall | **0.7217** |
| F1 Score | **0.4259** |

The selected threshold prioritizes higher recall, allowing the model to identify a greater proportion of risky borrowers while maintaining acceptable precision.

---

# ⚠ Limitations

Although the project demonstrates a complete end-to-end machine learning pipeline, several limitations remain.

- The dataset contains historical Lending Club loans (2007–2015) and may not fully represent current lending behavior.
- The dataset is naturally imbalanced, making credit risk prediction challenging.
- The deployed application uses 16 user inputs instead of all engineered training features.
- Recommended interest rates are illustrative and should not be interpreted as official lending offers.
- Business rules are simplified examples intended to demonstrate underwriting logic.
- The application is designed as an educational machine learning project rather than a production lending system.

---

# 🚀 Future Improvements

Several enhancements could further improve the project.

### Explainable AI

- SHAP value explanations
- Local feature importance
- Individual prediction explanations

### Machine Learning

- Probability calibration
- Additional ensemble methods
- Automated feature selection
- Bayesian hyperparameter optimization

### Application

- Loan repayment simulator
- PDF credit report generation
- Applicant history management
- REST API deployment
- Authentication and user accounts

### Data

- More recent lending datasets
- Alternative credit indicators
- Real-time financial information

---

# 📸 Application Preview

> *(Replace with screenshots after deployment.)*

### Home Screen

```
docs/images/home.png
```

### Prediction Dashboard

```
docs/images/prediction.png
```

---

# ⚙ Installation

Clone the repository.

```bash
git clone https://github.com/Bhumika2906/credit-risk-scoring-system.git
```

Move into the project directory.

```bash
cd credit-risk-scoring-system
```

Install dependencies.

```bash
pip install -r requirements.txt
```

Run the application.

```bash
streamlit run app.py
```

---

# 📦 Requirements

Main dependencies:

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-Learn
- XGBoost
- Plotly
- Joblib
- Matplotlib
- Seaborn

---

# 📚 References

### Dataset

Lending Club Loan Dataset (2007–2015)

https://www.kaggle.com/datasets/adarshsng/lending-club-loan-data-csv

---

### Libraries

- Scikit-Learn Documentation
- XGBoost Documentation
- Streamlit Documentation
- Plotly Documentation

---

# 🙋 Author

**Bhumika**

GitHub: **https://github.com/Bhumika2906**

---

# ⭐ Acknowledgements

This project was developed as an end-to-end machine learning project to gain practical experience in:

- Data Cleaning
- Exploratory Data Analysis
- Feature Engineering
- Credit Risk Modeling
- Machine Learning
- Model Evaluation
- Threshold Optimization
- Streamlit Application Development

The project demonstrates the complete workflow from raw financial data to an interactive deployment-ready credit risk prediction system.

---

## If you found this project helpful, consider giving it a ⭐ on GitHub!
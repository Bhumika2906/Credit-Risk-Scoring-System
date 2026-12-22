import json
from pathlib import Path

import joblib
import mlflow 
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "loan.csv"
MODELS_DIR = BASE_DIR / "models"
THRESHOLD = 0.45
MIN_RECALL = 0.70

RAW_COLS = [
    "annual_inc", "annual_inc_joint", "application_type", "dti", "dti_joint",
    "revol_bal", "revol_bal_joint", "revol_util", "emp_length", "home_ownership",
    "purpose", "term", "loan_amnt", "open_acc", "total_acc", "delinq_2yrs",
    "inq_last_6mths", "pub_rec", "mort_acc", "earliest_cr_line", "issue_d",
    "loan_status",
]

EMP_MAP = {
    "< 1 year": 0, "1 year": 1, "2 years": 2, "3 years": 3, "4 years": 4,
    "5 years": 5, "6 years": 6, "7 years": 7, "8 years": 8, "9 years": 9,
    "10+ years": 10,
}

NUMERICAL_COLS = [
    "term", "open_acc", "dti_effective", "mort_acc", "revol_util", "loan_amnt",
    "annual_inc", "total_acc", "delinq_2yrs", "inq_last_6mths", "pub_rec",
    "credit_history_years", "emp_length", "revol_bal_all",
]


def clean(X, stats):
    X = X.copy()
    joint = X["application_type"] == "Joint"

    X["dti_effective"] = X["dti"]
    m = joint & X["dti_joint"].notna()
    X.loc[m, "dti_effective"] = X.loc[m, "dti_joint"]

    X["revol_bal_all"] = X["revol_bal"]
    m = joint & X["revol_bal_joint"].notna()
    X.loc[m, "revol_bal_all"] = X.loc[m, "revol_bal_joint"]

    m = joint & X["annual_inc_joint"].notna()
    X.loc[m, "annual_inc"] = X.loc[m, "annual_inc_joint"]

    X["emp_length"] = X["emp_length"].map(EMP_MAP).fillna(stats["emp_length_median"])
    X["home_ownership"] = X["home_ownership"].replace("NONE", stats["home_ownership_mode"])
    X["mort_acc"] = X["mort_acc"].fillna(0)
    X["inq_last_6mths"] = X["inq_last_6mths"].fillna(0)
    X["revol_util"] = X["revol_util"].fillna(stats["revol_util_median"])
    X["term"] = X["term"].str.strip().map({"36 months": 0, "60 months": 1})

    issue = pd.to_datetime(X["issue_d"], format="%b-%Y")
    earliest = pd.to_datetime(X["earliest_cr_line"], format="%b-%Y")
    X["credit_history_years"] = ((issue - earliest).dt.days / 365.25).round(2)

    return X.drop(columns=[
        "dti", "dti_joint", "revol_bal", "revol_bal_joint", "annual_inc_joint",
        "issue_d", "earliest_cr_line", "application_type",
    ])


def to_target(status):
    return status.map(
        lambda s: 0 if s == "Fully Paid" else 1 if s in ("Charged Off", "Default") else np.nan
    )


df = pd.read_csv(DATA_PATH, usecols=RAW_COLS)

df = df[~df["loan_status"].str.contains("Does not meet the credit policy. Status:", na=False)].copy()
df["application_type"] = df["application_type"].replace("Joint App", "Joint")

X = df.drop(columns=["loan_status"])
y = df["loan_status"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.1, random_state=42, stratify=y
)

y_train, y_test = to_target(y_train), to_target(y_test)
X_train, y_train = X_train[y_train.notna()], y_train.dropna().astype(int)
X_test, y_test = X_test[y_test.notna()], y_test.dropna().astype(int)

stats = {
    "emp_length_median": float(X_train["emp_length"].map(EMP_MAP).median()),
    "revol_util_median": float(X_train["revol_util"].median()),
    "home_ownership_mode": X_train["home_ownership"].mode().iloc[0],
}

X_train = clean(X_train, stats)
X_test = clean(X_test, stats)

for col in ["home_ownership", "purpose"]:
    X_train = pd.get_dummies(X_train, columns=[col], drop_first=True, dtype=int)
    X_test = pd.get_dummies(X_test, columns=[col], drop_first=True, dtype=int)
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

dummy_cols = [c for c in X_train.columns if c.startswith(("home_ownership_", "purpose_"))]
selected_cols = NUMERICAL_COLS + dummy_cols
assert set(NUMERICAL_COLS) <= set(X_test.columns)

X_train = X_train[selected_cols]
X_test = X_test[selected_cols]

scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

# ------------------------------------MLFLOW-------------------------------------------------------
# MLFlow Tracking here keeps the record of every model experiment , store their results so we can compare them later


mlflow.set_tracking_uri(f"sqlite:///{BASE_DIR / 'mlflow.db'}") #tells mlflow where to store experiment records(using sqlite)
mlflow.set_experiment("credit_risk") #creates an experiment(folder) which contains related model runs(like lr , xgboost default , xgboost tuned)

best = {"auc": 0} #initialize the auc score to 0(which is worst) if any model have higher auc then then it will get updated

#own python func not built-in 
def log_run(name, model, params, deployable=True): #(name = name of experiment run , model = trained ml model , params = settings used to train model , deployable = whether to select model for final deployment(true/false))
    y_prob = model.predict_proba(X_test)[:, 1] #probab of default for every borrower (class 1: Risky/Default)
    y_pred = (y_prob >= THRESHOLD).astype(int) #converts prob into classification. why we dont use .predict bcoz it uses default threshold 0.5 but our threshold is 0.45(our own logic)
    auc = roc_auc_score(y_test, y_prob)

# 'with' block automatically finishes and logs the experiment when done
    with mlflow.start_run(run_name=name): # Mlflow opens a "slot" for this experiment run
        mlflow.log_params({**params, "threshold": THRESHOLD}) #take all the parameters from "params" dictionary and add the threshold 
        mlflow.log_metrics({
            "roc_auc": auc,
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
        })  # performance result of model
        mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle") # saves the trained model 
        recall = recall_score(y_test , y_pred)

    print(name, "ROC-AUC:", round(auc, 4), "Recall:", round(recall_score(y_test, y_pred), 4))
    if deployable and auc > best["auc"] and recall >= MIN_RECALL:    #selecting the best model with all conditions satisfied
        best.update(name=name, auc=auc, model=model)


# baselines (reference only, cutoffs were tuned for the class-weighted XGBoost)
lr = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(class_weight="balanced", random_state=42, max_iter=1000)),
])
lr.fit(X_train, y_train)
log_run("logistic_regression_balanced", lr, {"model": "LogisticRegression"}, deployable=False)

xgb_default = XGBClassifier(random_state=42, eval_metric="logloss").fit(X_train, y_train)
log_run("xgboost_default", xgb_default, {"model": "XGBoost"}, deployable=False)

xgb_spw = XGBClassifier(
    random_state=42, eval_metric="logloss", scale_pos_weight=scale_pos_weight
).fit(X_train, y_train)
log_run("xgboost_scale_pos_weight", xgb_spw, {"model": "XGBoost", "scale_pos_weight": scale_pos_weight})

param_dist = {
    "n_estimators": [100, 200, 300, 500],
    "max_depth": [3, 4, 5, 6, 7],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "min_child_weight": [1, 3, 5],
    "subsample": [0.8, 0.9, 1.0],
    "colsample_bytree": [0.8, 0.9, 1.0],
    "gamma": [0, 0.1, 0.3],
}

random_search = RandomizedSearchCV(
    estimator=XGBClassifier(
        random_state=42, eval_metric="logloss", scale_pos_weight=scale_pos_weight
    ),
    param_distributions=param_dist,
    n_iter=20,
    scoring="roc_auc",
    cv=3,
    random_state=42,
    n_jobs=1,
    verbose=1,
)
random_search.fit(X_train, y_train)
log_run(
    "xgboost_tuned",
    random_search.best_estimator_,
    {"model": "XGBoost", "scale_pos_weight": scale_pos_weight, **random_search.best_params_},
)

print("\nBest model:", best["name"], "ROC-AUC:", round(best["auc"], 4))

MODELS_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump(best["model"], MODELS_DIR / "xgb_credit_risk_streamlit.pkl")
joblib.dump(THRESHOLD, MODELS_DIR / "threshold.pkl")
joblib.dump(X_train.columns.tolist(), MODELS_DIR / "selected_features.pkl")
with open(MODELS_DIR / "preprocessing_stats.json", "w") as f:
    json.dump(stats, f, indent=2)

print("Model and artifacts saved successfully!")

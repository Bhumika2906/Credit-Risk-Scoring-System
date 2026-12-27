import joblib
import pandas as pd
from pathlib import Path

_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

def align_features(df):
    feature_columns = joblib.load(_MODELS_DIR / "selected_features.pkl")
    

    df = df.reindex(columns=feature_columns , fill_value=0)

    return df



def encode_features(df):
    """
    Encode all categorical features.
    """
    
    term_mapping={
        "36 months": 0,
        "60 months": 1
    }

    df["term"] = df["term"].map(term_mapping)

    emp_length_mapping = {
        "<1 year": 0,
        "1 year": 1,
        "2 years": 2,
        "3 years": 3,
        "4 years": 4,
        "5 years": 5,
        "6 years": 6,
        "7 years": 7,
        "8 years": 8,
        "9 years": 9,
        "10+ years": 10,
    }
    df["emp_length"] = df["emp_length"].map(emp_length_mapping)

    home_mapping = {
        "Rent" : "RENT",
        "Own" : "OWN",
        "Mortgage" : "MORTGAGE",
        "Other" : "OTHER",

    }
    df["home_ownership"] = df["home_ownership"].map(home_mapping)

    home_encoded = pd.get_dummies(
        df["home_ownership"],
        prefix="home_ownership"
    )

    df = pd.concat(
        [df.drop(columns=["home_ownership"]), home_encoded],
        axis=1
    )

    purpose_mapping = {
    "Credit Card": "credit_card",
    "Debt Consolidation": "debt_consolidation",
    "Educational": "educational",
    "Home Improvement": "home_improvement",
    "House": "house",
    "Major Purchase": "major_purchase",
    "Medical": "medical",
    "Relocation": "moving",
    "Other": "other",
    "Renewable Energy": "renewable_energy",
    "Business expenses": "small_business",
    "Vacation": "vacation",
    "Wedding": "wedding"
    }

    df["purpose"] = df["purpose"].map(purpose_mapping)
    
    purpose_encoded = pd.get_dummies(
        df["purpose"],
        prefix="purpose"
    )
        
    df = pd.concat(
        [df.drop(columns=["purpose"]), purpose_encoded],
        axis=1
    )
    
    return df         

def preprocess_input(user_input):
   
    df = encode_features(user_input.copy())
    df = align_features(df)
    df = df.astype(float)

    return df

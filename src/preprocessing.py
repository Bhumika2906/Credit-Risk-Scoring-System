import joblib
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
    home_columns = [
    "home_ownership_MORTGAGE",
    "home_ownership_OTHER",
    "home_ownership_OWN",
    "home_ownership_RENT"
]
    for col in home_columns:
        df[col] = 0

    selected_home = df.loc[0,"home_ownership"]
    selected_home = home_mapping[selected_home]
    column = f"home_ownership_{selected_home}"

    df[column] = 1

    df.drop(columns=["home_ownership"] , inplace=True)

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

    purpose_columns =[
       "purpose_credit_card",
        "purpose_debt_consolidation",
        "purpose_educational",
        "purpose_home_improvement",
        "purpose_house",
        "purpose_major_purchase",
        "purpose_medical",
        "purpose_moving",
        "purpose_other",
        "purpose_renewable_energy",
        "purpose_small_business",
        "purpose_vacation",
        "purpose_wedding"
    ]       

    for col in purpose_columns:
        df[col] = 0

    selected_purpose = df.loc[0,"purpose"]
    selected_purpose = purpose_mapping[selected_purpose]

    column= f"purpose_{selected_purpose}"

    df[column] = 1

    df.drop(columns=["purpose"], inplace=True)

    return df         

def preprocess_input(user_input):
   
    df = encode_features(user_input.copy())
    df = align_features(df)
    df = df.astype(float)

    return df

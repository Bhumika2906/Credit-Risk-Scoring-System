import joblib
from pathlib import Path
from src.preprocessing import preprocess_input

_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
model = joblib.load(_MODELS_DIR / "xgb_credit_risk_streamlit.pkl")


def predict(user_input_df):

    processed_df = preprocess_input(user_input_df)
    prediction = model.predict(processed_df)[0]
    probability = model.predict_proba(processed_df)[0][1]

    return prediction , probability



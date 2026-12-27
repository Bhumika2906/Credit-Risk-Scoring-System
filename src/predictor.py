import joblib
from pathlib import Path
from src.preprocessing import preprocess_input

_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
model = joblib.load(_MODELS_DIR / "xgb_credit_risk_streamlit.pkl")


def predict(user_input_df):

    processed_df = preprocess_input(user_input_df)
    probabilities = model.predict_proba(processed_df)[:,1]

    if len(probabilities) == 1:
        return float(probabilities[0])

    return probabilities



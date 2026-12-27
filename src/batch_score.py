import pandas as pd
from pathlib import Path

from src.predictor import predict
from src.risk_logic import calculate_risk

# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

INPUT_FILE = Path("data/sample_input.csv")
OUTPUT_DIR = Path("output")
OUTPUT_FILE = OUTPUT_DIR / "batch_predictions.csv"


# --------------------------------------------------
# REQUIRED INPUT COLUMNS
# --------------------------------------------------

REQUIRED_COLUMNS = [
    "term",
    "open_acc",
    "dti_effective",
    "revol_util",
    "loan_amnt",
    "annual_inc",
    "delinq_2yrs",
    "inq_last_6mths",
    "bankruptcy_history",
    "credit_history_years",
    "emp_length",
    "mort_acc",
    "total_acc",
    "revol_bal_all",
    "home_ownership",
    "purpose"
]


# --------------------------------------------------
# BATCH SCORING
# --------------------------------------------------

def main():

    # 1. Read input CSV
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    input_df = pd.read_csv(INPUT_FILE)

    # 2. Validate required columns
    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in input_df.columns

    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in CSV: {missing_columns}"
        )

    if input_df.empty:
        raise ValueError("Input CSV contains no borrowers.")

    if input_df[REQUIRED_COLUMNS].isnull().any().any():
        raise ValueError("Input CSV contains missing borrower values.")

    # 3. Prepare data for model prediction
    model_input = input_df.copy()

    bankruptcy_mapping = {
        "No": 0,
        "Yes": 1
    }

    model_input["pub_rec"] = (
        model_input["bankruptcy_history"].map(bankruptcy_mapping)
    )

    if model_input["pub_rec"].isnull().any():
        raise ValueError(
            "bankruptcy_history must contain only 'Yes' or 'No'."
        )

    model_input.drop(
        columns=["bankruptcy_history"],
        inplace=True

    )

    # 4. Predict all borrowers
    probabilities = predict(model_input)

    if len(input_df) == 1:
        probabilities = [probabilities]

    # 5. Apply risk logic to each borrower 
    predictions = []

    for i,(_,borrower) in enumerate(input_df.iterrows()):

        result = calculate_risk(
            probabilities[i],
            loan_amnt=borrower["loan_amnt"],
            annual_inc=borrower["annual_inc"],
            dti_effective=borrower["dti_effective"],
            revol_util=borrower["revol_util"],
            delinq_2yrs=borrower["delinq_2yrs"],
            bankruptcy=(
                borrower["bankruptcy_history"] == "Yes"
            ),
            inq_last_6mths=borrower["inq_last_6mths"]
        )

        predictions.append(result)

    # 6. Combine input data and predictions
    results_df = pd.concat(
        [
            input_df.reset_index(drop=True),
            pd.DataFrame(predictions) 
        ],
        axis = 1
    )

  # 7. Save output CSV
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(OUTPUT_FILE, index=False)

    print(f"Successfully scored {len(input_df)} borrowers.")
    print(f"Results saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()   



    
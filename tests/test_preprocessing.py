import pandas as pd
from src.preprocessing import preprocess_input

def test_preprocess_input_returns_31_numeric_features():
    #sample data
    borrower = {
        "term": "36 months",
        "open_acc": 10,
        "dti_effective": 18.5,
        "revol_util": 45.2,
        "loan_amnt": 10000,
        "annual_inc": 60000,
        "delinq_2yrs": 0,
        "inq_last_6mths": 1,
        "pub_rec": 0,
        "credit_history_years": 8.5,
        "emp_length": "5 years",
        "mort_acc": 2,
        "total_acc": 15,
        "revol_bal_all": 8000,
        "home_ownership": "Rent",
        "purpose": "Credit Card"
    }
    #convert borrower data into dataframe
    input_df = pd.DataFrame([borrower])

    #apply the actual preprocessing pipeline
    processed_df = preprocess_input(input_df)

    #cjeck o/p shape
    assert processed_df.shape == (1,31)

    # check numeric
    assert all(
        pd.api.types.is_numeric_dtype(dtype)
        for dtype in processed_df.dtypes
    )

    # check no missing values
    assert processed_df.isnull().sum().sum() == 0


import pandas as pd

from src.predictor import predict


def get_sample_borrower():

    return {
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

def test_single_borrower_prediction():

    borrower = pd.DataFrame([get_sample_borrower()])

    probability = predict(borrower)

    assert isinstance(probability , float)
    assert 0 <= probability <= 1

def test_multiple_borrower_prediction():
    borrower1 = get_sample_borrower()
    borrower2 = get_sample_borrower()

    borrower2["loan_amnt"] = 20000
    borrower2["annual_inc"] = 80000

    borrowers = pd.DataFrame([borrower1 , borrower2])

    probabilities = predict(borrowers)

    assert len(probabilities) == 2
    assert all(0 <= probability <= 1 for probability in probabilities)


#assert is a Python keyword used in testing to check whether a condition is true or false.

#If the condition is true, Python continues executing the test.

#If the condition is false, Python raises an AssertionError, and pytest marks that test as FAILED.

#Pytest follows a naming convention to automatically discover tests.

# By default, it looks for:
# - Files named test_*.py or *_test.py.
# - Functions whose names start with test_.
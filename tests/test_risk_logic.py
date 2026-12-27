from src.risk_logic import calculate_risk, THRESHOLD


def get_safe_borrower():
    """Borrower details that do not trigger any business rules."""

    return {
        "loan_amnt": 10000,
        "annual_inc": 60000,
        "dti_effective": 20,
        "revol_util": 45,
        "delinq_2yrs": 0,
        "bankruptcy": False,
        "inq_last_6mths": 1
    }

def test_low_risk_borrower_is_approved():

    borrower = get_safe_borrower()
    result = calculate_risk(0.20 , **borrower)

    assert result["risk_tier"] == "Low Risk"
    assert result["decision"] == "Approve"
    assert result["approved"] is True
    assert result["business_rule_triggered"] is False

def test_medium_risk_borrower_requires_review():
    borrower = get_safe_borrower()
    probability = (THRESHOLD + 0.75) / 2
    result = calculate_risk(probability , **borrower)

    assert result["risk_tier"] == "Medium Risk"
    assert result["decision"] == "Manual Review"
    assert result["approved"] is False

def test_high_risk_borrower_is_rejected():
    borrower = get_safe_borrower()

    result = calculate_risk(0.90, **borrower)

    assert result["risk_tier"] == "High Risk"
    assert result["decision"] == "Reject"
    assert result["approved"] is False

def test_bankruptcy_with_multiple_delinquencies_triggers_alert():

    borrower = get_safe_borrower()

    borrower["bankruptcy"] = True
    borrower["delinq_2yrs"] = 2

    result = calculate_risk(0.20,**borrower)

    assert result["decision"] == "Reject"
    assert result["business_rule_triggered"] is True
    assert result["business_rule_reason"] == (
        "Bankruptcy combined with multiple delinquencies violates lending policy."
    )

    
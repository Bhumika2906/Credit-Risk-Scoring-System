import joblib
from pathlib import Path
 
THRESHOLD = float(joblib.load(Path(__file__).resolve().parent.parent / "models" / "threshold.pkl"))
REJECT_CUTOFF = 0.75
 
def calculate_risk(probability,loan_amnt,
    annual_inc,
    dti_effective,
    revol_util,
    delinq_2yrs,
    bankruptcy,
    inq_last_6mths, prediction=None):
    """convert model probab into site metrics"""
 
    p = float(probability)
    default_probability = round(p * 100, 2)
    risk_score = round(default_probability)
 
    if p < THRESHOLD:
        risk_tier = "Low Risk"
    elif p < REJECT_CUTOFF:
        risk_tier = "Medium Risk"
    else:
        risk_tier = "High Risk"
 
    if p < THRESHOLD:
        decision = "Approve"
        decision_desc = "This loan application meets credit criteria."
        recommended_rate = "8% - 12%"
        approved = True
 
    
    elif p < REJECT_CUTOFF:
        decision = "Manual Review"
        decision_desc = "Moderate default risk. Additional income and credit verification recommended."
        recommended_rate = "13% - 20%"
        approved = False
 
    else:
        decision = "Reject"
        decision_desc = "Very high predicted default risk. Loan application is not recommended."
        recommended_rate = "N/A"
        approved = False
 

    # =====================================
    # Business Rules
    # =====================================
    business_rule_triggered = False
    business_rule_reason = ""

    loan_to_income = loan_amnt / max(annual_inc, 1)

    # Hard Reject Rules
    if loan_to_income > 10:
        decision = "Reject"
        decision_desc = "Requested loan amount is excessively high compared to annual income."
        recommended_rate = "N/A"
        approved = False

        business_rule_triggered = True
        business_rule_reason = "Loan-to-Income ratio exceeds the maximum lending policy."


    elif dti_effective > 50:
        decision = "Reject"
        decision_desc = "Debt-to-Income ratio exceeds lending policy."
        recommended_rate = "N/A"
        approved = False

        business_rule_triggered = True
        business_rule_reason = "Debt-to-Income ratio is above the permitted threshold."

    elif bankruptcy and delinq_2yrs >= 2:
        decision = "Reject"
        decision_desc = "Bankruptcy history with multiple recent delinquencies."
        recommended_rate = "N/A"
        approved = False

        business_rule_triggered = True
        business_rule_reason = "Bankruptcy combined with multiple delinquencies violates lending policy."

    # Manual Review Rules
    elif loan_to_income > 6:
        decision = "Manual Review"
        decision_desc = "High loan-to-income ratio. Additional income verification required."
        recommended_rate = "13% - 20%"
        approved = False

        business_rule_triggered = True
        business_rule_reason = "High Loan-to-Income ratio requires manual underwriting."


    elif dti_effective > 40:
        decision = "Manual Review"
        decision_desc = "High Debt-to-Income ratio. Further financial review recommended."
        recommended_rate = "13% - 20%"
        approved = False

        business_rule_triggered = True
        business_rule_reason = "Debt-to-Income ratio exceeds the preferred limit."


    elif revol_util > 90:
        decision = "Manual Review"
        decision_desc = "Very high credit utilization detected."
        recommended_rate = "13% - 20%"
        approved = False

        business_rule_triggered = True
        business_rule_reason = "Credit utilization above 90% requires manual review."

    elif inq_last_6mths >= 8:
        decision = "Manual Review"
        decision_desc = "Multiple recent credit inquiries require additional verification."
        recommended_rate = "13% - 20%"
        approved = False

        business_rule_triggered = True
        business_rule_reason = "Large number of recent credit inquiries."



    return {
        "default_probability": default_probability,
        "risk_score": risk_score,
        "risk_tier": risk_tier,
        "decision": decision,
        "decision_description": decision_desc,
        "recommended_interest_rate": recommended_rate,
        "approved": approved,
        "business_rule_triggered": business_rule_triggered,
        "business_rule_reason": business_rule_reason,
    }    


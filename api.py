from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Literal
import pandas as pd

from src.predictor import predict
from src.risk_logic import calculate_risk

#create fastapi application
app = FastAPI(title="Credit Risk Scoring API") #creates the "app" object and all the routes are attached to this object 

#-----------------------------------------------------------------
# /health only checks "Is the server alive?"
#-----------------------------------------------------------------
@app.get("/health") #get used to retrieve info from a server 
def health_check():
    return {
        "status": "healthy",
        "message":"Credit Risk API is running"
    }


# --------------------------------------------------
# PYDANTIC INPUT VALIDATION
# --------------------------------------------------
# Pydantic is used by fastapi to validate incoming data against a defined schema 
# when incoming is not valid or anything missing FastAPI returns HTTP 422 - Unprocessable Entity

class ApplicantInput(BaseModel):

    term: Literal["36 months","60 months"]
    open_acc: int = Field(ge=0) #field must be greater than equal to 0
    dti_effective: float = Field(ge=0 , le=100)
    revol_util: float = Field(ge=0 , le=100)
    loan_amnt: float = Field(ge=0)
    annual_inc: float = Field(ge=0)
    delinq_2yrs: int = Field(ge=0 , le=20)
    inq_last_6mths: int = Field(ge=0)
    bankruptcy_history: Literal["No" , "Yes"]
    credit_history_years: float = Field(ge=0)

    emp_length: Literal[
        "<1 year" , "1 year" , "2 years" , "3 years" , "4 years", "5 years", "6 years", "7 years",
        "8 years", "9 years", "10+ years"
    ]

    mort_acc: int = Field(ge=0)
    total_acc: int = Field(ge=0)
    revol_bal_all: float = Field(ge=0)
    home_ownership: Literal["Rent", "Own", "Mortgage", "Other"]
    purpose: Literal[
        "Credit Card",
        "Debt Consolidation",
        "Educational",
        "Home Improvement",
        "House",
        "Major Purchase",
        "Medical",
        "Relocation",
        "Other",
        "Renewable Energy",
        "Business expenses",
        "Vacation",
        "Wedding"
    ]

# --------------------------------------------------
# 3. PREDICTION ENDPOINT
# --------------------------------------------------

@app.post("/predict")
def predict_risk(applicant: ApplicantInput):

    user_input = applicant.dict()

    user_input["pub_rec"] = (
        1 if user_input.pop("bankruptcy_history") == "Yes" else 0
    )

    input_df = pd.DataFrame([user_input])

    probability = predict(input_df)

    result = calculate_risk(
        probability,
        loan_amnt=user_input["loan_amnt"],
        annual_inc=user_input["annual_inc"],
        dti_effective=user_input["dti_effective"],
        revol_util=user_input["revol_util"],
        delinq_2yrs=user_input["delinq_2yrs"],
        bankruptcy=(user_input["pub_rec"] == 1),
        inq_last_6mths=user_input["inq_last_6mths"],
    )

    return result


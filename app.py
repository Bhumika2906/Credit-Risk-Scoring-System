import streamlit as st
import plotly.graph_objects as go
from src.preprocessing import preprocess_input
from src.predictor import predict
from src.risk_logic import calculate_risk
import pandas as pd

# ----------------------------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Credit Risk Scoring System",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ----------------------------------------------------------------------------
# GLOBAL CSS
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(1200px 700px at 8% -5%, rgba(124,58,237,0.25) 0%, rgba(124,58,237,0) 55%),
            radial-gradient(1000px 800px at 100% 10%, rgba(236,72,153,0.12) 0%, rgba(236,72,153,0) 50%),
            radial-gradient(1400px 900px at 50% 120%, rgba(59,130,246,0.18) 0%, rgba(59,130,246,0) 55%),
            #06060c;
        color: #e9e9f2;
    }

    #MainMenu, footer, header {visibility: hidden;}
    .block-container {padding-top: 1rem; padding-bottom: 2rem; max-width: 1450px;}

    .glass-card {
        background: rgba(255,255,255,0.035);
        border: 1px solid rgba(255,255,255,0.09);
        border-radius: 18px;
        padding: 22px 24px;
        backdrop-filter: blur(6px);
        margin-bottom: 16px;
    }

    .app-logo-wrap {display:flex; align-items:center; gap:14px;}
    .app-logo {
        width: 44px; height: 44px; border-radius: 12px;
        background: linear-gradient(135deg,#7c3aed,#ec4899);
        display:flex; align-items:center; justify-content:center;
        font-size: 22px; font-weight:700; color:white;
        box-shadow: 0 0 22px rgba(124,58,237,0.55);
    }
    .app-title {font-size: 24px; font-weight: 800; color:#f5f5fa; margin:0; line-height:1.1;}
    .app-subtitle {font-size: 13px; color:#9a9aad; margin:2px 0 0 0;}

    .section-title {font-size: 18px; font-weight: 700; color:#f5f5fa; margin-bottom:2px;}
    .section-subtitle {font-size: 12.5px; color:#8f8fa3; margin-bottom: 14px;}
    .section-title-accent {color:#a78bfa; font-size:18px; font-weight:700; margin-bottom:2px;}

    .field-label {
        font-size: 12.5px; font-weight: 600; color:#cfcfe0;
        margin-bottom: 4px; margin-top: 2px;
    }

    div[data-baseweb="input"] > div,
    div[data-baseweb="select"] > div,
    .stNumberInput > div > div {
        background-color: rgba(255,255,255,0.045) !important;
        border: 1px solid rgba(255,255,255,0.12) !important;
        border-radius: 10px !important;
        color: #f0f0f5 !important;
    }
    input, textarea { color: #f0f0f5 !important; }
    .stSelectbox svg { color:#9a9aad !important; }

    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg,#7c3aed 0%,#c026d3 50%,#f97316 100%);
        border: none;
        color: white;
        font-weight: 700;
        font-size: 15px;
        padding: 12px 18px;
        border-radius: 12px;
        width: auto;
        min-width: 130px;
        box-shadow: 0 6px 22px rgba(192,38,211,0.35);
        transition: transform 0.15s ease;
        margin-top: 8px;
    }
    div.stButton > button[kind="primary"]:hover {
        transform: translateY(-1px);
        box-shadow: 0 8px 26px rgba(192,38,211,0.5);
    }

    div.stButton > button[kind="secondary"] {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.14);
        color: #d8d8e6;
        border-radius: 10px;
        font-size: 13px;
        font-weight: 600;
        padding: 6px 16px;
        float: right;
        transition: all 0.3s ease;
    }
    div.stButton > button[kind="secondary"]:hover {
        background: rgba(255,255,255,0.08);
        border: 1px solid rgba(255,255,255,0.25);
        box-shadow: 0 0 12px rgba(167,139,250,0.2);
    }
    div.stButton > button[kind="secondary"]:active {
        background: rgba(167,139,250,0.4);
        border: 1px solid rgba(167,139,250,0.6);
        color: #f5f5fa;
        box-shadow: 0 0 20px rgba(167,139,250,0.5);
        transform: scale(0.98);
    }
    div.stButton > button[kind="secondary"]:focus {
        background: rgba(167,139,250,0.3);
        box-shadow: 0 0 15px rgba(167,139,250,0.4);
    }

    .metric-card {
        background: rgba(255,255,255,0.035);
        border: 1px solid rgba(255,255,255,0.09);
        border-radius: 14px;
        padding: 16px 18px;
        text-align: left;
        height: 100%;
    }
    .metric-label {font-size: 12px; color:#a9a9bd; font-weight:600; margin-bottom:6px;}
    .metric-value {font-size: 28px; font-weight: 800; margin: 0;}
    .metric-caption {font-size: 11px; color:#8f8fa3; margin-top:2px;}

    .decision-box {
        border-radius: 14px;
        padding: 18px 22px;
        display:flex; align-items:center; justify-content:space-between;
        margin-top: 20px;
        margin-bottom: 40px;
    }
    .decision-reject {
        background: rgba(239,68,68,0.07);
        border: 1px solid rgba(239,68,68,0.45);
    }
    .decision-approve {
        background: rgba(34,197,94,0.07);
        border: 1px solid rgba(34,197,94,0.45);
    }
    .decision-review {
        background: rgba(245,158,11,0.07);
        border: 1px solid rgba(245,158,11,0.45);
    }
    .decision-icon-reject {
        width:42px; height:42px; border-radius:12px;
        background: rgba(239,68,68,0.18); color:#ef4444;
        display:flex; align-items:center; justify-content:center;
        font-size:20px; font-weight:800; margin-right:14px;
    }
    .decision-icon-approve {
        width:42px; height:42px; border-radius:12px;
        background: rgba(34,197,94,0.18); color:#22c55e;
        display:flex; align-items:center; justify-content:center;
        font-size:20px; font-weight:800; margin-right:14px;
    }
    .decision-icon-review {
        width:42px; height:42px; border-radius:12px;
        background: rgba(245,158,11,0.18); color:#f59e0b;
        display:flex; align-items:center; justify-content:center;
        font-size:20px; font-weight:800; margin-right:14px;
    }
    .decision-label {font-size:12px; color:#a9a9bd; font-weight:600;}
    .decision-value-reject {font-size:22px; font-weight:800; color:#ef4444; margin:2px 0;}
    .decision-value-approve {font-size:22px; font-weight:800; color:#22c55e; margin:2px 0;}
    .decision-value-review {font-size:22px; font-weight:800; color:#f59e0b; margin:2px 0;}
    .decision-desc {font-size:12px; color:#8f8fa3;}

    .business-rule-box{
       border-radius:14px;
       padding:16px 18px;
       margin-top:-20px;
       margin-bottom:28px;

       background:rgba(245,158,11,0.07);
       border:1px solid rgba(245,158,11,0.45);

       display:flex;
       align-items:flex-start;
       gap:14px;

       backdrop-filter:blur(6px);
    }

   .business-rule-icon{
    width:40px;
    height:40px;
    border-radius:12px;

    background:rgba(245,158,11,0.18);
    color:#fbbf24;

    display:flex;
    align-items:center;
    justify-content:center;

    font-size:20px;
    font-weight:700;

    flex-shrink:0;
    }

   .business-rule-title{
    font-size:15px;
    font-weight:700;
    color:#f5f5fa;
    margin-bottom:4px;
    }

   .business-rule-text{
    font-size:13px;
    line-height:1.5;
    color:#cfcfe0;
    }

   .business-rule-reason{
    margin-top:6px;
    color:#fbbf24;
    font-weight:600;
    }

    .badge-high {
        display:inline-block; padding:5px 14px; border-radius:8px;
        background: rgba(239,68,68,0.15); border:1px solid rgba(239,68,68,0.5);
        color:#f87171; font-weight:700; font-size:12px;
    }
    .badge-medium {
        display:inline-block; padding:5px 14px; border-radius:8px;
        background: rgba(245,158,11,0.15); border:1px solid rgba(245,158,11,0.5);
        color:#fbbf24; font-weight:700; font-size:12px;
    }
    .badge-low {
        display:inline-block; padding:5px 14px; border-radius:8px;
        background: rgba(34,197,94,0.15); border:1px solid rgba(34,197,94,0.5);
        color:#4ade80; font-weight:700; font-size:12px;
    }

    .factor-row {margin-bottom: 12px;}
    .factor-top {display:flex; justify-content:space-between; margin-bottom:4px;}
    .factor-name {font-size: 13px; color:#e2e2ee; font-weight:600;}
    .factor-impact-high {font-size: 11.5px; color:#f87171; font-weight:700;}
    .factor-impact-medium {font-size: 11.5px; color:#fbbf24; font-weight:700;}
    .factor-impact-low {font-size: 11.5px; color:#9a9aad; font-weight:700;}
    .factor-bar-bg {
        width:100%; height:6px; border-radius:6px;
        background: rgba(255,255,255,0.08); overflow:hidden;
    }
    .factor-bar-fill-high {height:6px; border-radius:6px; background: linear-gradient(90deg,#ef4444,#f87171);}
    .factor-bar-fill-medium {height:6px; border-radius:6px; background: linear-gradient(90deg,#f59e0b,#fbbf24);}
    .factor-bar-fill-low {height:6px; border-radius:6px; background: linear-gradient(90deg,#6b7280,#9ca3af);}

    .about-icon {
        width:42px; height:42px; border-radius:12px;
        background: rgba(124,58,237,0.18); color:#a78bfa;
        display:flex; align-items:center; justify-content:center;
        font-size:20px; margin-right:14px;
    }
    .legend-dot {display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:6px;}

    .about-card-inner {
        display:flex;
        align-items:center;
        gap:16px;
    }
    .about-card-main {flex:1 1 auto;}
    .about-card-side {
        border-left: 1px solid rgba(255,255,255,0.1);
        padding-left:16px;
        display:flex;
        flex-direction:column;
        gap:6px;
        min-width:240px;
    }

    @media (max-width: 768px) {
        .block-container {
            padding-left: 0.7rem;
            padding-right: 0.7rem;
            padding-top: 0.7rem;
        }

        .app-logo-wrap {
            flex-direction: column;
            align-items: flex-start;
            gap: 10px;
        }

        .app-title {
            font-size: 20px;
        }

        .app-subtitle {
            font-size: 12px;
        }

        .glass-card,
        .metric-card,
        .decision-box,
        .business-rule-box {
            padding: 16px;
        }

        .decision-box {
            flex-direction: column;
            align-items: flex-start;
            gap: 10px;
        }

        .decision-box > div:last-child {
            text-align: left !important;
            width: 100%;
        }

        .business-rule-box {
            flex-direction: column;
            align-items: flex-start;
            margin-top: 0;
        }

        .business-rule-icon {
            margin-bottom: 4px;
        }

        div.stButton > button[kind="primary"],
        div.stButton > button[kind="secondary"] {
            width: 100% !important;
            min-width: unset !important;
            float: none !important;
            margin-bottom: 8px;
        }

        .about-card-inner {
            flex-direction: column;
            align-items: flex-start;
        }

        .about-card-side {
            border-left: none;
            border-top: 1px solid rgba(255,255,255,0.1);
            padding-left: 0;
            padding-top: 12px;
            min-width: unset;
            width: 100%;
        }

        .factor-top {
            flex-direction: column;
            align-items: flex-start;
            gap: 2px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# SESSION STATE & RESET
# ----------------------------------------------------------------------------
DEFAULTS = {
    "annual_income": 65000.0,
    "loan_amount": 15000.0,
    "loan_term": "36 months",
    "employment_length": "3 years",
    "home_ownership": "Rent",
    "loan_purpose": "Debt Consolidation",
    "mortgage_accounts": 0,
    "dti": 22.5,
    "open_accounts": 8,
    "total_accounts": 12,
    "credit_history_length": 7.5,
    "delinq_2yrs": 0,
    "credit_utilization": 45.0,
    "revolving_balance": 1200.0,
    "credit_inquiries": 2,
    "bankruptcy_history": "No",
}

for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

if "has_prediction" not in st.session_state:
    st.session_state.has_prediction = True

def clear_all():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v
    st.session_state.has_prediction = True

# ----------------------------------------------------------------------------
# HEADER
# ----------------------------------------------------------------------------
head_col1, head_col2 = st.columns([0.82, 0.18])
with head_col1:
    st.markdown(
        """
        <div class="app-logo-wrap">
            <div class="app-logo">⚡</div>
            <div>
                <p class="app-title">Credit Risk Scoring System</p>
                <p class="app-subtitle">Predict loan default risk and get instant decision</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with head_col2:
    st.button("↺ Clear All", key="clear_all_btn", type="secondary", on_click=clear_all)

# ----------------------------------------------------------------------------
# MAIN DASHBOARD
# ----------------------------------------------------------------------------
st.markdown('<div style="height:6px;"></div>', unsafe_allow_html=True)
left_col, right_col = st.columns([1, 1.15], gap="large")

# LEFT COLUMN: APPLICANT FORM
with left_col:
    st.markdown('<p class="section-title">Applicant Information</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-subtitle">Enter borrower details to predict credit risk</p>', unsafe_allow_html=True)

    r1c1, r1c2 = st.columns(2)
    with r1c1:
        st.markdown('<div class="field-label">1. Loan Term</div>', unsafe_allow_html=True)
        st.selectbox("Loan Term", ["36 months", "60 months"], key="loan_term", label_visibility="collapsed")
    with r1c2:
        st.markdown('<div class="field-label">2. Open Accounts</div>', unsafe_allow_html=True)
        st.number_input("Open Accounts", min_value=0, step=1, key="open_accounts", label_visibility="collapsed")

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        st.markdown('<div class="field-label">3. DTI Effective (%)</div>', unsafe_allow_html=True)
        st.number_input("DTI", min_value=0.0, max_value=100.0, step=0.5, key="dti", label_visibility="collapsed")
    with r2c2:
        st.markdown('<div class="field-label">4. Credit Utilization (%)</div>', unsafe_allow_html=True)
        st.number_input("Credit Utilization", min_value=0.0, max_value=100.0, step=1.0, key="credit_utilization", label_visibility="collapsed")

    r3c1, r3c2 = st.columns(2)
    with r3c1:
        st.markdown('<div class="field-label">5. Loan Amount (USD)</div>', unsafe_allow_html=True)
        st.number_input("Loan Amount", min_value=0.0, step=500.0, key="loan_amount", label_visibility="collapsed")
    with r3c2:
        st.markdown('<div class="field-label">6. Annual Income (USD)</div>', unsafe_allow_html=True)
        st.number_input("Annual Income", min_value=0.0, step=1000.0, key="annual_income", label_visibility="collapsed")

    r4c1, r4c2 = st.columns(2)
    with r4c1:
        st.markdown('<div class="field-label">7. Past Due Payments (Last 2 Years)</div>', unsafe_allow_html=True)
        st.number_input("Past Due Payments (Last 2 Years)", min_value=0, max_value=20, step=1, key="delinq_2yrs", label_visibility="collapsed")
    with r4c2:
        st.markdown('<div class="field-label">8. Credit Inquiries Last 6 Months</div>', unsafe_allow_html=True)
        st.number_input("Credit Inquiries", min_value=0, step=1, key="credit_inquiries", label_visibility="collapsed")

    r5c1, r5c2 = st.columns(2)
    with r5c1:
        st.markdown('<div class="field-label">9. Bankruptcy History</div>', unsafe_allow_html=True)
        st.selectbox("Bankruptcy History", ["No", "Yes"], key="bankruptcy_history", label_visibility="collapsed")
    with r5c2:
        st.markdown('<div class="field-label">10. Credit History Length</div>', unsafe_allow_html=True)
        st.number_input("Credit History Length", min_value=0.0, step=0.5, key="credit_history_length", label_visibility="collapsed")

    r6c1, r6c2 = st.columns(2)
    with r6c1:
        st.markdown('<div class="field-label">11. Employment Length</div>', unsafe_allow_html=True)
        st.selectbox(
            "Employment Length",
            ["<1 year", "1 year", "2 years", "3 years", "4 years", "5 years", "6 years", "7 years", "8 years", "9 years", "10+ years"],
            key="employment_length",
            label_visibility="collapsed",
        )
    with r6c2:
        st.markdown('<div class="field-label">12. Mortgage Accounts</div>', unsafe_allow_html=True)
        st.number_input("Mortgage Accounts", min_value=0, step=1, key="mortgage_accounts", label_visibility="collapsed")

    r7c1, r7c2 = st.columns(2)
    with r7c1:
        st.markdown('<div class="field-label">13. Total Accounts</div>', unsafe_allow_html=True)
        st.number_input("Total Accounts", min_value=0, step=1, key="total_accounts", label_visibility="collapsed")
    with r7c2:
        st.markdown('<div class="field-label">14. Revolving Balance All (USD)</div>', unsafe_allow_html=True)
        st.number_input("Revolving Balance All", min_value=0.0, step=50.0, key="revolving_balance", label_visibility="collapsed")

    r8c1, r8c2 = st.columns(2)
    with r8c1:
        st.markdown('<div class="field-label">15. Home Ownership</div>', unsafe_allow_html=True)
        st.selectbox("Home Ownership", ["Rent", "Own", "Mortgage", "Other"], key="home_ownership", label_visibility="collapsed")
    with r8c2:
        st.markdown('<div class="field-label">16. Purpose of Loan</div>', unsafe_allow_html=True)
        st.selectbox(
            "Purpose of Loan",
            [
                "Debt Consolidation",
                "Credit Card",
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
                "Wedding",
            ],
            key="loan_purpose",
            label_visibility="collapsed",
        )


    predict_clicked = st.button("Predict Risk", key="predict_btn", type="primary")
    if predict_clicked:
        try:
            user_input = {
                "term": st.session_state.loan_term,
                "open_acc": st.session_state.open_accounts,
                "dti_effective": st.session_state.dti,
                "mort_acc": st.session_state.mortgage_accounts,
                "revol_util": st.session_state.credit_utilization,
                "loan_amnt": st.session_state.loan_amount,
                "annual_inc": st.session_state.annual_income,
                "total_acc": st.session_state.total_accounts,
                "delinq_2yrs": st.session_state.delinq_2yrs,
                "inq_last_6mths": st.session_state.credit_inquiries,
                "pub_rec": 1 if st.session_state.bankruptcy_history == "Yes" else 0,
                "credit_history_years": st.session_state.credit_history_length,
                "emp_length": st.session_state.employment_length,
                "revol_bal_all": st.session_state.revolving_balance,
                "home_ownership": st.session_state.home_ownership,
                "purpose": st.session_state.loan_purpose,
            }

            input_df = pd.DataFrame([user_input])
            prediction, probability = predict(input_df)

            st.session_state.risk_result = calculate_risk(
                probability,
                loan_amnt=user_input["loan_amnt"],
                annual_inc=user_input["annual_inc"],
                dti_effective=user_input["dti_effective"],
                revol_util=user_input["revol_util"],
                delinq_2yrs=user_input["delinq_2yrs"],
                bankruptcy=(user_input["pub_rec"] == 1),
                inq_last_6mths=user_input["inq_last_6mths"],
            )

        except Exception as e:
            st.error("An unexpected error occurred while generating the prediction.")
            with st.expander("Technical Details"):
                st.code(str(e))
# -------------------------------------------------------------------------

if "risk_result" not in st.session_state:
    st.session_state.risk_result = {
        "default_probability": 0.0,
        "risk_score": 0,
        "risk_tier": "NaN",
        "decision": "Approve",
        "decision_description": "Click Predict Risk to generate prediction.",
        "recommended_interest_rate": "N/A",
        "approved": False
    }

risk = st.session_state.risk_result

default_prob = risk["default_probability"]
base_score = risk["risk_score"]
risk_tier = risk["risk_tier"]

decision = risk["decision"]
decision_desc = risk["decision_description"]

rec_rate = risk["recommended_interest_rate"]

business_rule_triggered = risk.get("business_rule_triggered", False)
business_rule_reason = risk.get("business_rule_reason", "")

if rec_rate == "N/A":
    rec_desc = "Not recommended for lending"
else:
    rec_desc = "Suggested lending APR"

is_approved = risk["approved"]

if risk_tier == "Low Risk":
    tier_color = "#22c55e"
    badge_class = "badge-low"

elif risk_tier == "Medium Risk":
    tier_color = "#fbbf24"
    badge_class = "badge-medium"

else:
    tier_color = "#ef4444"
    badge_class = "badge-high"

def employment_years(value):
    mapping = {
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
    return mapping.get(value, 0)


def factor_level(score):
    if score >= 75:
        return "High Impact", "high"
    if score >= 45:
        return "Medium Impact", "medium"
    return "Low Impact", "low"


def build_prediction_factors():
    annual_income = max(float(st.session_state.annual_income), 1.0)
    loan_to_income = float(st.session_state.loan_amount) / annual_income
    credit_history = float(st.session_state.credit_history_length)
    emp_years = employment_years(st.session_state.employment_length)

    factors = [
    ("Loan Term", 100 if st.session_state.loan_term == "60 months" else 50),

    ("Home Ownership", {
        "Rent": 100,
        "Other": 90,
        "Own": 60,
        "Mortgage": 30
    }.get(st.session_state.home_ownership, 50)),

    ("DTI (%)",
     min(float(st.session_state.dti) / 40 * 100, 100)),

    ("Credit Utilization",
     min(float(st.session_state.credit_utilization) / 90 * 100, 100)),

    ("Credit Inquiries",
     min(float(st.session_state.credit_inquiries) / 6 * 100, 100)),

    ("Delinquencies",
     min(float(st.session_state.delinq_2yrs) / 3 * 100, 100)),

    ("Annual Income",
     max(100 - min(float(st.session_state.annual_income) / 200000 * 100, 100), 0)),

    ("Loan Amount",
     min(float(st.session_state.loan_amount) / 50000 * 100, 100)),

    ("Credit History",
     max((10 - credit_history) / 10 * 100, 0)),
    ]

    top_factors = sorted(factors, key=lambda item: item[1], reverse=True)[:5]
    rows = []
    for name, score in top_factors:
        impact_text, impact_class = factor_level(score)
        width = max(round(score), 8)
        rows.append(
            f'<div class="factor-row"><div class="factor-top"><span class="factor-name">{name}</span>'
            f'<span class="factor-impact-{impact_class}">{impact_text}</span></div>'
            f'<div class="factor-bar-bg"><div class="factor-bar-fill-{impact_class}" style="width:{width}%;"></div></div></div>'
        )

    return "".join(rows)

# RIGHT COLUMN: PREDICTION RESULT & ANALYTICS
with right_col:
    # 1. Metric Cards & Decision Banner
    st.markdown('<p class="section-title-accent">Prediction Result</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-subtitle">Based on the information provided</p>', unsafe_allow_html=True)

    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Default Probability ⓘ</div><p class="metric-value" style="color:{tier_color};">{default_prob}%</p><div class="metric-caption">Probability of Default</div></div>', unsafe_allow_html=True)
    with m2:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Risk Score ⓘ</div><p class="metric-value" style="color:#f5f5fa;">{base_score}</p><div class="metric-caption">Out of 100 (High is Riskier)</div></div>', unsafe_allow_html=True)
    with m3:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Risk Tier ⓘ</div><p class="metric-value" style="color:{tier_color}; font-size:24px;">{risk_tier}</p><div class="metric-caption">{"High" if base_score>=67 else "Moderate" if base_score>=34 else "Low"} probability of default</div></div>', unsafe_allow_html=True)

    if decision == "Approve":
        decision_class = "decision-approve"
        icon_class = "decision-icon-approve"
        icon_symbol = "OK"
        val_class = "decision-value-approve"
    elif decision == "Manual Review":
        decision_class = "decision-review"
        icon_class = "decision-icon-review"
        icon_symbol = "!"
        val_class = "decision-value-review"
    else:
        decision_class = "decision-reject"
        icon_class = "decision-icon-reject"
        icon_symbol = "X"
        val_class = "decision-value-reject"

    st.markdown(
        f"""
        <div class="decision-box {decision_class}">
            <div style="display:flex; align-items:center;">
                <div class="{icon_class}">{icon_symbol}</div>
                <div>
                    <div class="decision-label">Decision</div>
                    <div class="{val_class}">{decision}</div>
                    <div class="decision-desc">{decision_desc}</div>
                </div>
            </div>
            <div style="text-align:right;">
                <div class="decision-label">Recommended Interest Rate ⓘ</div>
                <div class="{val_class}">{rec_rate}</div>
                <div class="decision-desc">{rec_desc}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    if business_rule_triggered:
        st.markdown(
        f"""
<div class="business-rule-box">
<div class="business-rule-icon">
⚠
</div>
<div>
<div class="business-rule-title">
Business Rule Triggered
</div>
<div class="business-rule-text">
This application triggered one or more predefined lending policies during the credit risk assessment. 
The final lending decision considers both the machine learning prediction and business policy evaluation to ensure
compliance with underwriting standards.
</div>
<div class="business-rule-reason">
Reason: {business_rule_reason}
</div>
</div>
</div>
        """,
        unsafe_allow_html=True,
        )


    # 2. Risk Score Gauge & Top Prediction Factors
    gcol, fcol = st.columns([1, 1.1])

    with gcol:
        st.markdown('<p class="section-title" style="font-size:16px;">Risk Score Gauge</p>', unsafe_allow_html=True)
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=base_score,
            number={"font": {"size": 40, "color": tier_color, "family": "Plus Jakarta Sans"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 0, "showticklabels": False},
                "bar": {"color": "rgba(255,255,255,0.85)", "thickness": 0.12},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 45], "color": "#22c55e"},
                    {"range": [45, 75], "color": "#f59e0b"},
                    {"range": [75, 100], "color": "#ef4444"},
                ],
                "threshold": {
                    "line": {"color": "white", "width": 4},
                    "thickness": 0.85,
                    "value": base_score,
                },
            },
        ))
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#e9e9f2"},
            height=200,
            margin=dict(l=15, r=15, t=25, b=0),
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.markdown(
            f"""
            <div style="text-align:center; margin-top:-40px">
                <div style="margin-top:8px;"><span class="{badge_class}">{risk_tier}</span></div>
            </div>
            """, unsafe_allow_html=True
        )

    with fcol:
        st.markdown('<p class="section-title" style="font-size:16px;">Top Prediction Factors ⓘ</p>', unsafe_allow_html=True)
        st.markdown('<p class="section-subtitle">Key feature impacts on default probability</p>', unsafe_allow_html=True)
        st.markdown(build_prediction_factors(), unsafe_allow_html=True)
    # 3. Bottom About This Score Card
    st.markdown(
        """
        <div class="glass-card about-card" style="margin-bottom:0px; margin-top:30px">
            <div class="about-card-inner">
                <div class="about-icon">🛡️</div>
                <div class="about-card-main">
                    <div class="section-title" style="font-size:15px;">About This Score</div>
                    <div class="decision-desc" style="margin-top:4px; line-height:1.4;">
                        This score is calculated based on the information provided. A higher risk score indicates a higher probability of loan default.
                    </div>
                </div>
                <div class="about-card-side">
                    <div style="display:flex; justify-content:space-between; font-size:11px;"><span style="color:#4ade80; font-weight:700;">🟢 0 - 44 Low Risk</span><span style="color:#8f8fa3;">Low default prob</span></div>
                    <div style="display:flex; justify-content:space-between; font-size:11px;"><span style="color:#fbbf24; font-weight:700;">🟡 45 - 69 Medium Risk</span><span style="color:#8f8fa3;">Moderate default prob</span></div>
                    <div style="display:flex; justify-content:space-between; font-size:11px;"><span style="color:#f87171; font-weight:700;">🔴 75 - 100 High Risk</span><span style="color:#8f8fa3;">High default prob</span></div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

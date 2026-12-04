from pathlib import Path
import pickle

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "xgb_model.pkl"
ENCODERS_PATH = ROOT / "models" / "encoders.pkl"

st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="centered",
)


@st.cache_resource
def load_artifacts():
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(ENCODERS_PATH, "rb") as f:
        encoders = pickle.load(f)
    return model, encoders


model, encoders = load_artifacts()

st.title("🏦 Loan Approval Prediction")
st.caption(
    "XGBoost model trained on the Loan Approval Prediction dataset. "
    "Educational demo only — not a real credit decision."
)

st.subheader("Applicant details")
left, right = st.columns(2)

with left:
    person_age = st.number_input("Age", min_value=18, max_value=100, value=30, step=1)
    person_income = st.number_input(
        "Annual income (USD)", min_value=0, value=60000, step=1000
    )
    person_home_ownership = st.selectbox(
        "Home ownership", encoders["person_home_ownership"].classes_
    )
    person_emp_length = st.number_input(
        "Employment length (years)", min_value=0.0, max_value=60.0, value=5.0, step=0.5
    )
    loan_intent = st.selectbox("Loan purpose", encoders["loan_intent"].classes_)

with right:
    loan_grade = st.selectbox("Loan grade", encoders["loan_grade"].classes_)
    loan_amnt = st.number_input("Loan amount (USD)", min_value=500, value=8000, step=500)

    # The dataset stores loan_percent_income as a decimal ratio (e.g. 0.17 = 17%).
    suggested_ratio = min(loan_amnt / person_income, 1.0) if person_income > 0 else 0.0
    loan_percent_income = st.number_input(
        "Loan amount as a fraction of annual income",
        min_value=0.0,
        max_value=1.0,
        value=float(round(suggested_ratio, 2)),
        step=0.01,
        help="Decimal ratio: 0.20 means the loan is 20% of annual income.",
    )
    cb_person_default_on_file = st.selectbox(
        "Previous default on file?", encoders["cb_person_default_on_file"].classes_
    )
    cb_person_cred_hist_length = st.number_input(
        "Credit history length (years)", min_value=0, max_value=60, value=4, step=1
    )

if st.button("Predict", type="primary"):
    if person_income <= 0:
        st.warning("Please enter a positive annual income.")
        st.stop()

    input_data = {
        "person_age": [person_age],
        "person_income": [person_income],
        "person_home_ownership": [person_home_ownership],
        "person_emp_length": [person_emp_length],
        "loan_intent": [loan_intent],
        "loan_grade": [loan_grade],
        "loan_amnt": [loan_amnt],
        "loan_percent_income": [loan_percent_income],
        "cb_person_default_on_file": [cb_person_default_on_file],
        "cb_person_cred_hist_length": [cb_person_cred_hist_length],
    }

    df = pd.DataFrame(input_data)
    for col, encoder in encoders.items():
        df[col] = encoder.transform(df[col].astype(str))

    df = df[model.feature_names_in_]

    # Raw dataset encoding: 1 = rejected, 0 = approved.
    # Report the probability of class 0 (approved) so the label matches the app.
    probabilities = model.predict_proba(df)[0]
    approval_probability = float(probabilities[list(model.classes_).index(0)])

    if approval_probability >= 0.5:
        st.success(
            f"Loan approved — estimated approval probability: {approval_probability:.1%}"
        )
    else:
        st.error(
            f"Loan not approved — estimated approval probability: {approval_probability:.1%}"
        )

    st.progress(approval_probability)
    st.caption(
        "The 0.5 cut-off is a default. A real lender would tune it to the cost "
        "of false approvals versus false rejections."
    )

with st.expander("About the model and the label encoding"):
    st.write(
        "The raw dataset uses `loan_status = 1` for rejected applications and "
        "`loan_status = 0` for approved ones. The model is trained on that raw "
        "label, so this app reports the probability of class 0 (approved)."
    )

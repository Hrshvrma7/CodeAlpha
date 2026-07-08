import streamlit as st
import pandas as pd
import joblib

# Load files
model = joblib.load("best_credit_model.pkl")
encoders = joblib.load("encoders.pkl")

st.title("💳 Creditworthiness Prediction System")

person_age = st.number_input("Age", 18, 100)

person_income = st.number_input(
    "Annual Income",
    min_value=0.0
)

person_home_ownership = st.selectbox(
    "Home Ownership",
    encoders["person_home_ownership"].classes_
)

person_emp_length = st.number_input(
    "Employment Length (Years)",
    min_value=0.0
)

loan_intent = st.selectbox(
    "Loan Intent",
    encoders["loan_intent"].classes_
)

loan_grade = st.selectbox(
    "Loan Grade",
    encoders["loan_grade"].classes_
)

loan_amnt = st.number_input(
    "Loan Amount",
    min_value=0.0
)

loan_int_rate = st.number_input(
    "Interest Rate",
    min_value=0.0
)

loan_percent_income = st.number_input(
    "Loan Percent Income",
    min_value=0.0
)

cb_person_default_on_file = st.selectbox(
    "Previous Default",
    encoders["cb_person_default_on_file"].classes_
)

cb_person_cred_hist_length = st.number_input(
    "Credit History Length",
    min_value=0
)

if st.button("Predict"):

    home = encoders["person_home_ownership"].transform(
        [person_home_ownership]
    )[0]

    intent = encoders["loan_intent"].transform(
        [loan_intent]
    )[0]

    grade = encoders["loan_grade"].transform(
        [loan_grade]
    )[0]

    default = encoders[
        "cb_person_default_on_file"
    ].transform(
        [cb_person_default_on_file]
    )[0]

    loan_to_income_ratio = (
        loan_amnt / person_income
        if person_income > 0 else 0
    )

    income_per_credit_year = (
        person_income /
        (cb_person_cred_hist_length + 1)
    )

    data = pd.DataFrame({
        "person_age":[person_age],
        "person_income":[person_income],
        "person_home_ownership":[home],
        "person_emp_length":[person_emp_length],
        "loan_intent":[intent],
        "loan_grade":[grade],
        "loan_amnt":[loan_amnt],
        "loan_int_rate":[loan_int_rate],
        "loan_percent_income":[loan_percent_income],
        "cb_person_default_on_file":[default],
        "cb_person_cred_hist_length":[cb_person_cred_hist_length],
        "loan_to_income_ratio":[loan_to_income_ratio],
        "income_per_credit_year":[income_per_credit_year]
    })

    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0][1]

    if prediction == 1:
        st.error(
            f"⚠️ High Credit Risk\n\nProbability: {probability:.2%}"
        )
    else:
        st.success(
            f"✅ Low Credit Risk\n\nProbability: {probability:.2%}"
        )
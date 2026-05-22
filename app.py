import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Credit Scoring Model", layout="centered")

st.title("Credit Scoring Model")
st.markdown(
    "This app predicts whether a customer has **Good Credit Risk** or **Bad Credit Risk** "
    "based on financial and personal details."
)

@st.cache_resource
def load_model():
    model = joblib.load("models/credit_model.pkl")
    return model

@st.cache_data
def load_feature_columns():
    cols = joblib.load("models/feature_columns.pkl")
    return cols

model = load_model()
feature_columns = load_feature_columns()

st.sidebar.title("Project Info")
st.sidebar.markdown("**Task:** Credit Scoring Model")
st.sidebar.markdown("**Tech Stack:** Python, Pandas, NumPy, Scikit-learn, Streamlit, Joblib")
st.sidebar.markdown("**Model:** RandomForestClassifier")
st.sidebar.markdown("**Dataset:** German Credit Data (1000 records)")

st.header("Enter Customer Details")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=18, max_value=100, value=30)
    job = st.number_input("Job", min_value=0, max_value=3, value=1, help="0=Unemployed, 1=Unskilled, 2=Skilled, 3=Highly Skilled")
    credit_amount = st.number_input("Credit Amount", min_value=0, value=2000)
    duration = st.number_input("Duration (months)", min_value=1, max_value=72, value=12)

with col2:
    sex = st.selectbox("Sex", ["male", "female"])
    housing = st.selectbox("Housing", ["own", "rent", "free"])
    saving_account = st.selectbox("Saving Accounts", ["little", "moderate", "quite rich", "rich", "unknown"])
    checking_account = st.selectbox("Checking Account", ["little", "moderate", "rich", "unknown"])
    purpose = st.selectbox(
        "Purpose",
        [
            "car",
            "radio/TV",
            "furniture/equipment",
            "education",
            "business",
            "domestic appliances",
            "repairs",
            "vacation/others",
        ],
    )

input_data = {
    "Age": age,
    "Sex": sex,
    "Job": job,
    "Housing": housing,
    "Saving accounts": saving_account,
    "Checking account": checking_account,
    "Credit amount": credit_amount,
    "Duration": duration,
    "Purpose": purpose,
}

input_df = pd.DataFrame([input_data])

categorical_cols = ["Sex", "Housing", "Saving accounts", "Checking account", "Purpose"]
input_df = pd.get_dummies(input_df, columns=categorical_cols, drop_first=False)

input_df = input_df.reindex(columns=feature_columns, fill_value=0)

if st.button("Predict Credit Risk", type="primary"):
    prediction = model.predict(input_df)[0]

    if prediction == 1:
        st.success(" Good Credit Risk")
    else:
        st.warning(" Bad Credit Risk")

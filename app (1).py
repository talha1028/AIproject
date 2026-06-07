import streamlit as st
import joblib
import numpy as np

st.set_page_config(
    page_title="Contract Risk Classifier",
    page_icon="📋",
    layout="centered"
)

st.title("📋 Contract Risk Classifier")
st.markdown(
    "Predict whether a client will commit to a contract (term deposit subscription) "
    "based on their profile and interaction history."
)
st.markdown("---")

@st.cache_resource
def load_artifacts():
    model  = joblib.load("model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

try:
    model, scaler = load_artifacts()
    st.success("Model loaded successfully!")
except FileNotFoundError:
    st.error("model.pkl or scaler.pkl not found. Run the notebook first to generate them.")
    st.stop()

st.subheader("Client & Contract Details")

col1, col2 = st.columns(2)

with col1:
    age      = st.number_input("Age", min_value=18, max_value=100, value=35)
    balance  = st.number_input("Yearly Balance (EUR)", min_value=-10000, max_value=100000, value=1500)
    duration = st.number_input("Last Contact Duration (seconds)", min_value=0, max_value=5000, value=200)
    campaign = st.number_input("Contacts This Campaign", min_value=1, max_value=50, value=2)
    pdays    = st.number_input("Days Since Last Contact (-1 = never)", min_value=-1, max_value=999, value=-1)
    previous = st.number_input("Contacts Before This Campaign", min_value=0, max_value=50, value=0)
    day      = st.number_input("Last Contact Day of Month", min_value=1, max_value=31, value=15)

with col2:
    job_map      = {"Admin": 0, "Blue-collar": 1, "Entrepreneur": 2, "Housemaid": 3,
                    "Management": 4, "Retired": 5, "Self-employed": 6, "Services": 7,
                    "Student": 8, "Technician": 9, "Unemployed": 10, "Unknown": 11}
    marital_map  = {"Divorced": 0, "Married": 1, "Single": 2}
    edu_map      = {"Primary": 0, "Secondary": 1, "Tertiary": 2, "Unknown": 3}
    contact_map  = {"Cellular": 0, "Telephone": 1, "Unknown": 2}
    month_map    = {"Jan":0,"Feb":1,"Mar":2,"Apr":3,"May":4,"Jun":5,
                    "Jul":6,"Aug":7,"Sep":8,"Oct":9,"Nov":10,"Dec":11}
    poutcome_map = {"Failure": 0, "Other": 1, "Success": 2, "Unknown": 3}

    job      = st.selectbox("Job Type",      list(job_map.keys()))
    marital  = st.selectbox("Marital Status", list(marital_map.keys()))
    edu      = st.selectbox("Education Level", list(edu_map.keys()))
    default  = st.selectbox("Credit in Default?", ["No", "Yes"])
    housing  = st.selectbox("Has Housing Loan?",  ["No", "Yes"])
    loan     = st.selectbox("Has Personal Loan?", ["No", "Yes"])
    contact  = st.selectbox("Contact Type", list(contact_map.keys()))
    month    = st.selectbox("Last Contact Month", list(month_map.keys()))
    poutcome = st.selectbox("Previous Campaign Outcome", list(poutcome_map.keys()))

st.markdown("---")

if st.button("Predict Contract Risk", use_container_width=True):
    features = np.array([[
        age,
        job_map[job],
        marital_map[marital],
        edu_map[edu],
        1 if default == "Yes" else 0,
        balance,
        1 if housing == "Yes" else 0,
        1 if loan    == "Yes" else 0,
        contact_map[contact],
        day,
        month_map[month],
        duration,
        campaign,
        pdays,
        previous,
        poutcome_map[poutcome],
    ]])

    features_scaled = scaler.transform(features)
    prediction      = model.predict(features_scaled)[0]
    probability     = model.predict_proba(features_scaled)[0]

    st.markdown("### Prediction Result")

    if prediction == 1:
        st.success("LOW RISK - Client is likely to commit to the contract.")
        st.metric("Commitment Probability", f"{probability[1]*100:.1f}%")
    else:
        st.error("HIGH RISK - Client is unlikely to commit to the contract.")
        st.metric("Rejection Probability", f"{probability[0]*100:.1f}%")

    col_a, col_b = st.columns(2)
    col_a.metric("Contract Commitment (Yes)", f"{probability[1]*100:.1f}%")
    col_b.metric("Contract Rejection (No)",   f"{probability[0]*100:.1f}%")

st.markdown("---")
st.caption("Assignment 4 - AI Course | UCI Bank Marketing Dataset | Models: LR, DT, SVM, MLP")

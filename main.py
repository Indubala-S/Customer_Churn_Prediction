import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page config
st.set_page_config(page_title="Customer Churn Prediction")

# Title
st.header("Customer Churn Prediction")

st.markdown("This application estimates whether a customer is **likely to leave (churn)** or **stay**, "
            "based on the details you provide.")

# Load the saved pipeline/model
model_file = Path("model") / "customer_churn_pipeline.pkl"
if model_file.exists():
    model = joblib.load(model_file)
else:
    st.error(" Model file not found. Please check 'Model/customer_churn_pipeline.pkl'.")
    st.stop()

# Input section
st.subheader("Provide Customer Information:")

col1, col2 = st.columns(2)

with col1:
    gender = st.radio("Gender", ["Male", "Female"])
    senior = st.selectbox("Senior Citizen", ["No", "Yes"])
    partner = st.radio("Partner", ["Yes", "No"])
    dependents = st.radio("Dependents", ["Yes", "No"])
    tenure = st.slider("Tenure (in months)", 0, 100, 12)
    phone_service = st.radio("Phone Service", ["Yes", "No"])
    multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

with col2:
    online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
    online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
    device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
    tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    paperless = st.radio("Paperless Billing", ["Yes", "No"])
    payment = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"
    ])
    monthly = st.slider("Monthly Charges($)", min_value=0, max_value=150, step=1, value=50)
    total = st.slider("Total Charges ($)", min_value=0, max_value=10000, step=50, value=1000)

# Convert Senior Citizen → numeric
senior_val = 1 if senior == "Yes" else 0

# DataFrame for prediction
input_data = pd.DataFrame([{
    "gender": gender,
    "SeniorCitizen": senior_val,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone_service,
    "MultipleLines": multiple_lines,
    "InternetService": internet,
    "OnlineSecurity": online_security,
    "OnlineBackup": online_backup,
    "DeviceProtection": device_protection,
    "TechSupport": tech_support,
    "StreamingTV": streaming_tv,
    "StreamingMovies": streaming_movies,
    "Contract": contract,
    "PaperlessBilling": paperless,
    "PaymentMethod": payment,
    "MonthlyCharges": monthly,
    "TotalCharges": total
}])

st.write("### Input Summary")
st.dataframe(input_data)

# Predict button
if st.button("Predict Churn"):
    result = model.predict(input_data)[0]

    if result == 1:
        st.error(" Prediction: This customer is **likely to CHURN**.")
    else:
        st.success(" Prediction: This customer is **likely to STAY**.")

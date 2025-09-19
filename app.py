# app.py
import streamlit as st
import pandas as pd
import joblib

# Load trained pipelines
soh_model = joblib.load("soh_model.pkl")
rul_model = joblib.load("rul_model.pkl")

st.title("🔋 EV Battery Health Monitoring (SOH & RUL Prediction)")

st.write("Enter the battery parameters to predict **State of Health (SOH)** and **Remaining Useful Life (RUL)**.")

# Dynamic input fields (based on dataset features)
features = soh_model.feature_names_in_

input_data = {}
for feature in features:
    input_data[feature] = st.number_input(f"{feature}", value=0.0)

# Convert to DataFrame
input_df = pd.DataFrame([input_data])

if st.button("🔮 Predict"):
    soh_pred = soh_model.predict(input_df)[0]
    rul_pred = rul_model.predict(input_df)[0]

    st.success(f"🔋 Predicted SOH: {soh_pred:.2f}")
    st.success(f"⏳ Predicted RUL: {rul_pred:.2f} cycles")

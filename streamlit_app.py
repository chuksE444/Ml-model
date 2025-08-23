# streamlit_app_full.py

import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load trained model
model = joblib.load("stroke_prediction_model.pkl")

# ------------------------
# Page Title
# ------------------------
st.markdown(
    "<h1 style='text-align: center; color: #4B9CD3;'> Stroke Risk Prediction App</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='text-align: center;'>Enter patient details in the sidebar to predict stroke risk.</p>",
    unsafe_allow_html=True,
)

# ------------------------
# Sidebar Inputs
# ------------------------
st.sidebar.header("📋 Patient Information")

age = st.sidebar.number_input("Age", min_value=0, max_value=120, value=50)
gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
hypertension = st.sidebar.selectbox("Hypertension", [0, 1])
heart_disease = st.sidebar.selectbox("Heart Disease", [0, 1])
ever_married = st.sidebar.selectbox("Ever Married", ["Yes", "No"])
work_type = st.sidebar.selectbox(
    "Work Type", ["Private", "Self-employed", "Govt_job", "children", "Never_worked"]
)
residence_type = st.sidebar.selectbox("Residence Type", ["Urban", "Rural"])
avg_glucose_level = st.sidebar.number_input(
    "Average Glucose Level", min_value=0.0, max_value=500.0, value=100.0
)
bmi = st.sidebar.number_input("BMI", min_value=0.0, max_value=60.0, value=25.0)
smoking_status = st.sidebar.selectbox(
    "Smoking Status", ["never smoked", "formerly smoked", "smokes", "Unknown"]
)

# ------------------------
# Feature Engineering
# ------------------------
if age < 30:
    age_group = "Young"
elif age < 60:
    age_group = "Adult"
else:
    age_group = "Senior"

if bmi < 18.5:
    bmi_group = "Underweight"
elif bmi < 25:
    bmi_group = "Normal"
elif bmi < 30:
    bmi_group = "Overweight"
else:
    bmi_group = "Obese"

# ------------------------
# Encode Features
# ------------------------
def encode_features(df):
    df["ever_married"] = df["ever_married"].map({"Yes": 1, "No": 0})
    df["gender"] = df["gender"].map({"Male": 1, "Female": 0})

    df = pd.get_dummies(
        df,
        columns=["work_type", "Residence_type", "smoking_status", "age_group", "bmi_group"],
        drop_first=True,
    )

    expected_cols = model.feature_names_in_
    for col in expected_cols:
        if col not in df.columns:
            df[col] = 0
    df = df[expected_cols]
    return df

# ------------------------
# Prediction
# ------------------------
if st.sidebar.button(" Predict Stroke Risk"):
    input_df = pd.DataFrame(
        {
            "age": [age],
            "gender": [gender],
            "hypertension": [hypertension],
            "heart_disease": [heart_disease],
            "ever_married": [ever_married],
            "work_type": [work_type],
            "Residence_type": [residence_type],
            "avg_glucose_level": [avg_glucose_level],
            "bmi": [bmi],
            "smoking_status": [smoking_status],
            "age_group": [age_group],
            "bmi_group": [bmi_group],
        }
    )

    input_df_encoded = encode_features(input_df)

    prediction = model.predict(input_df_encoded)
    probability = model.predict_proba(input_df_encoded)[0][1]

    risk = "High Risk of Stroke" if prediction[0] == 1 else "Low Risk of Stroke"

    st.markdown(
        f"<div style='background-color:#f0f8ff;padding:15px;border-radius:10px;'>"
        f"<h3 style='color:#333;'>Predicted Stroke Risk: {risk}</h3>"
        f"<p style='color:#555;'>Probability of Stroke: <b>{probability:.2f}</b></p>"
        f"</div>",
        unsafe_allow_html=True,
    )


 # ------------------------
    # Display Image based on Prediction
    # ------------------------
    if prediction[0] == 1:
        st.image("high_risk.png", caption=" High Risk of Stroke", use_column_width=True)
    else:
        st.image("low_risk.png", caption=" Low Risk of Stroke", use_column_width=True)

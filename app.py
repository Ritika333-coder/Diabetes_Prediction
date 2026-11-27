import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = "models/model.pkl"

st.set_page_config(page_title="Diabetes Risk Prediction", layout="centered")

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f2942 100%);
        color: #f8fafc;
    }
    .block-container {
        background-color: rgba(30, 41, 59, 0.78);
        padding: 2.5rem 2.5rem 2rem 2.5rem;
        border-radius: 16px;
        border: 1px solid rgba(148, 163, 184, 0.2);
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
        margin-top: 2rem;
    }
    div.stButton > button {
        width: 100%;
        background: linear-gradient(90deg, #0284c7, #2563eb);
        color: white;
        font-weight: 600;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1.2rem;
        margin-top: 0.8rem;
    }
    div.stButton > button:hover {
        background: linear-gradient(90deg, #0369a1, #1d4ed8);
        color: white;
    }
</style>
""", unsafe_allow_html=True)

st.title("Diabetes Risk Prediction")
st.write("Enter patient diagnostic values below to estimate diabetes risk.")

model = joblib.load(MODEL_PATH)

col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=2)
    glucose = st.number_input("Glucose (mg/dL)", min_value=1, max_value=250, value=148)
    blood_pressure = st.number_input("Blood Pressure (mm Hg)", min_value=1, max_value=150, value=72)
    skin_thickness = st.number_input("Skin Thickness (mm)", min_value=1, max_value=100, value=35)

with col2:
    insulin = st.number_input("Insulin (mu U/ml)", min_value=1, max_value=900, value=120)
    bmi = st.number_input("BMI", min_value=10.0, max_value=70.0, value=33.6, step=0.1)
    dpf = st.number_input("Diabetes Pedigree Function", min_value=0.05, max_value=3.0, value=0.627, step=0.001)
    age = st.number_input("Age (years)", min_value=1, max_value=120, value=50)

if st.button("Predict Risk"):
    patient = pd.DataFrame([{
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": dpf,
        "Age": age
    }])

    pred = int(model.predict(patient)[0])
    prob = float(model.predict_proba(patient)[0][1]) * 100

    st.subheader("Prediction Result")
    if pred == 1:
        st.error(f"Positive ({prob:.2f}% probability)")
    else:
        st.success(f"Negative ({prob:.2f}% probability)")

import joblib
import pandas as pd

MODEL_PATH = "models/model.pkl"
model = joblib.load(MODEL_PATH)


def run_prediction(record: dict):
    frame = pd.DataFrame([record])
    pred = model.predict(frame)[0]
    prob = model.predict_proba(frame)[0][1]
    label = "Positive" if pred == 1 else "Negative"
    return label, round(prob * 100, 2)


if __name__ == "__main__":
    patient = {
        "Pregnancies": 2,
        "Glucose": 148,
        "BloodPressure": 72,
        "SkinThickness": 35,
        "Insulin": 120,
        "BMI": 33.6,
        "DiabetesPedigreeFunction": 0.627,
        "Age": 50
    }

    result, risk = run_prediction(patient)
    print(f"Result: {result} ({risk}% probability)")

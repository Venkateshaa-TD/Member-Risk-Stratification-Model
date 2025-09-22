from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI()

# --- Load models ---
risk_label_model = joblib.load("risk_label_model.pkl")
risk_30d_model = joblib.load("risk_30d_model.pkl")
risk_60d_model = joblib.load("risk_60d_model.pkl")
risk_90d_model = joblib.load("risk_90d_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")

# --- Define features (must match training) ---
features = [
    'AGE', 'GENDER', 'RENAL_DISEASE', 'PARTA', 'PARTB', 'HMO', 'PARTD',
    'ALZHEIMER', 'HEARTFAILURE', 'CANCER', 'PULMONARY', 'OSTEOPOROSIS',
    'RHEUMATOID', 'STROKE', 'TE_OUT', 'TE_CAR', 'TOTAL_CLAIMS_COST',
    'IN_ADM', 'OUT_VISITS', 'BMI', 'BP_S', 'GLUCOSE', 'HbA1c',
    'CHOLESTEROL', 'ED_VISITS', 'COMOR_COUNT', 'RX_ADH'
]

@app.post("/predict")
def predict_member(data: dict):
    # Convert input into dataframe
    df = pd.DataFrame([data], columns=features)

    # Predict with all models
    risk_label_pred = risk_label_model.predict(df)[0]
    risk_label_str = label_encoder.inverse_transform([risk_label_pred])[0]

    risk_30d_pred = float(risk_30d_model.predict(df)[0])
    risk_60d_pred = float(risk_60d_model.predict(df)[0])
    risk_90d_pred = float(risk_90d_model.predict(df)[0])

    # ✅ Clamp predictions to 0–100 range
    risk_30d_pred = max(0, min(100, risk_30d_pred))
    risk_60d_pred = max(0, min(100, risk_60d_pred))
    risk_90d_pred = max(0, min(100, risk_90d_pred))

    return {
        "risk_label": risk_label_str,
        "risk_30d": risk_30d_pred,
        "risk_60d": risk_60d_pred,
        "risk_90d": risk_90d_pred
    }

import pandas as pd
import joblib
from xgboost import XGBClassifier, XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

print("🔥 Script started...")

# --- Load dataset ---
df = pd.read_csv("training_data .csv")
print("✅ Dataset loaded")
print(f"Dataset Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")

# --- Define features & targets ---
features = ['AGE', 'GENDER', 'RENAL_DISEASE', 'PARTA', 'PARTB', 'HMO', 'PARTD',
            'ALZHEIMER', 'HEARTFAILURE', 'CANCER', 'PULMONARY', 'OSTEOPOROSIS',
            'RHEUMATOID', 'STROKE', 'TE_OUT', 'TE_CAR', 'TOTAL_CLAIMS_COST',
            'IN_ADM', 'OUT_VISITS', 'BMI', 'BP_S', 'GLUCOSE', 'HbA1c',
            'CHOLESTEROL', 'ED_VISITS', 'COMOR_COUNT', 'RX_ADH']
targets = ['RISK_LABEL', 'RISK_30D', 'RISK_60D', 'RISK_90D']

X = df[features]
print(f"✅ Features: {features}")
print(f"✅ Targets: {targets}")

# --- Encode classification target ---
label_encoder = LabelEncoder()
df["RISK_LABEL_ENC"] = label_encoder.fit_transform(df["RISK_LABEL"])
print(f"✅ Target encoded mapping: {dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))}")

# --- Training helper ---
def train_and_save(X, y, filename, is_classification=True):
    if is_classification:
        model = XGBClassifier(use_label_encoder=False, eval_metric="mlogloss")
    else:
        model = XGBRegressor()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model.fit(X_train, y_train)

    if is_classification:
        y_pred = model.predict(X_test)
        print("Accuracy:", accuracy_score(y_test, y_pred))
        print("Classification Report:\n", classification_report(y_test, y_pred))
        print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

    joblib.dump(model, filename)
    print(f"✅ Model saved: {filename}")

# --- Train all models ---
train_and_save(X, df["RISK_LABEL_ENC"], "risk_label_model.pkl", is_classification=True)
train_and_save(X, df["RISK_30D"], "risk_30d_model.pkl", is_classification=False)
train_and_save(X, df["RISK_60D"], "risk_60d_model.pkl", is_classification=False)
train_and_save(X, df["RISK_90D"], "risk_90d_model.pkl", is_classification=False)

# --- Save encoder so API can decode predictions ---
joblib.dump(label_encoder, "label_encoder.pkl")
print("✅ Label encoder saved!")

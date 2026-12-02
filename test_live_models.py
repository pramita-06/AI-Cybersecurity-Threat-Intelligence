
import pandas as pd
import joblib
from pathlib import Path

print("======================================")
print("TESTING AI MODELS ON LIVE NETWORK DATA")
print("======================================")

# 1. Load live traffic data
df = pd.read_csv("data/live_flows.csv")

# 2. Load Random Forest model and supporting files
classifier = joblib.load("models/threat_classifier.pkl")
label_encoder = joblib.load("models/label_encoder.pkl")
rf_features = joblib.load("models/feature_names.pkl")

# 3. Load Isolation Forest and supporting files
anomaly_model = joblib.load("models/anomaly_detector.pkl")
anomaly_features = joblib.load("models/anomaly_features.pkl")
scaler = joblib.load("models/anomaly_scaler.pkl")

# 4. Prepare live data
df = df.replace([float("inf"), float("-inf")], float("nan"))
df = df.fillna(0)

# 5. Random Forest prediction
X_rf = df[rf_features]
rf_predictions = classifier.predict(X_rf)

predicted_labels = label_encoder.inverse_transform(
    rf_predictions.astype(int)
)

# 6. Isolation Forest prediction
X_anomaly = df[anomaly_features]
X_scaled = scaler.transform(X_anomaly)

anomaly_predictions = anomaly_model.predict(X_scaled)

# 7. Display results
df["RF Prediction"] = predicted_labels

df["Anomaly Status"] = [
    "Anomaly" if prediction == -1 else "Normal"
    for prediction in anomaly_predictions
]

print("\nTOTAL LIVE FLOWS:", len(df))

print("\nRANDOM FOREST RESULTS:")
print(df["RF Prediction"].value_counts())

print("\nISOLATION FOREST RESULTS:")
print(df["Anomaly Status"].value_counts())

print("\nSAMPLE PREDICTIONS:")
print(df[[
    "Destination Port",
    "RF Prediction",
    "Anomaly Status"
]].head(10).to_string(index=False))

# 8. Save prediction results
df.to_csv("data/live_predictions.csv", index=False)

print("\nPredictions saved to data/live_predictions.csv")
print("\nAI MODEL TEST COMPLETED!")

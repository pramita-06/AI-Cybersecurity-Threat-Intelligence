
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

print("=" * 55)
print("AI CYBERSECURITY THREAT INTELLIGENCE")
print("ISOLATION FOREST ANOMALY DETECTION")
print("=" * 55)

# 1. Load the cleaned dataset
data_path = Path("data/prepared_dataset_new.csv")
data = pd.read_csv(data_path)

print("\nDataset loaded successfully.")
print("Rows:", len(data))
print("Columns:", len(data.columns))

# 2. Separate features and labels
X = data.drop(columns=["Label"]).copy()
y = data["Label"].astype(str).str.strip()

# Clean numeric features
X = X.apply(pd.to_numeric, errors="coerce")
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(0)

# 3. Split data while preserving class distribution
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 4. Keep only BENIGN traffic for training
X_train_benign = X_train[y_train == "BENIGN"]

print("\nTraining using BENIGN traffic only.")
print("Benign training samples:", len(X_train_benign))
print("Testing samples:", len(X_test))

if len(X_train_benign) == 0:
    raise ValueError("No BENIGN training samples found!")

# 5. Scale features using benign training data
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train_benign)
X_test_scaled = scaler.transform(X_test)

# 6. Train Isolation Forest
print("\nTraining Isolation Forest...")

model = IsolationForest(
    n_estimators=100,
    contamination="auto",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_scaled)

print("Training completed!")

# 7. Predict anomalies
predictions = model.predict(X_test_scaled)

# Convert labels:
# BENIGN = 0
# Attack = 1
y_true = (y_test != "BENIGN").astype(int)

# Isolation Forest:
# Normal = 1
# Anomaly = -1
y_pred = (predictions == -1).astype(int)

# 8. Display results
normal_count = int(np.sum(predictions == 1))
anomaly_count = int(np.sum(predictions == -1))

print("\n" + "=" * 55)
print("ANOMALY DETECTION RESULTS")
print("=" * 55)

print("Normal predictions:", normal_count)
print("Anomaly predictions:", anomaly_count)
print("Total tested:", len(predictions))

print("\nEVALUATION METRICS")
print("-" * 40)

print("Accuracy:", round(accuracy_score(y_true, y_pred), 4))
print("Precision:", round(precision_score(y_true, y_pred, zero_division=0), 4))
print("Recall:", round(recall_score(y_true, y_pred, zero_division=0), 4))
print("F1 Score:", round(f1_score(y_true, y_pred, zero_division=0), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("\nClassification Report:")
print(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["BENIGN", "ATTACK"],
        zero_division=0
    )
)

# 9. Save the trained model and scaler
models_dir = Path("models")
models_dir.mkdir(exist_ok=True)

joblib.dump(model, models_dir / "anomaly_detector.pkl")
joblib.dump(scaler, models_dir / "anomaly_scaler.pkl")
joblib.dump(list(X.columns), models_dir / "anomaly_features.pkl")

print("\nSaved files:")
print("models/anomaly_detector.pkl")
print("models/anomaly_scaler.pkl")
print("models/anomaly_features.pkl")

print("\nAnomaly detection training completed!")

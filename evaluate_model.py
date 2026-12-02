
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. File locations
DATA_FILE = Path("data/prepared_dataset_new.csv")
MODEL_DIR = Path("models")

MODEL_FILE = MODEL_DIR / "threat_classifier.pkl"
ENCODER_FILE = MODEL_DIR / "label_encoder.pkl"
FEATURE_FILE = MODEL_DIR / "feature_names.pkl"

print("=" * 60)
print("SAVED RANDOM FOREST MODEL EVALUATION")
print("=" * 60)

# 2. Check required files
for path in [DATA_FILE, MODEL_FILE, ENCODER_FILE, FEATURE_FILE]:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path.resolve()}")

# 3. Load the existing saved model
model = joblib.load(MODEL_FILE)
encoder = joblib.load(ENCODER_FILE)
feature_names = joblib.load(FEATURE_FILE)

# 4. Load dataset
print("\nLoading dataset...")
df = pd.read_csv(DATA_FILE)

if "Label" not in df.columns:
    raise ValueError("Dataset has no Label column.")

missing = [c for c in feature_names if c not in df.columns]
if missing:
    raise ValueError(f"Dataset is missing features: {missing}")

X = df[feature_names].apply(pd.to_numeric, errors="coerce")
X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
y = df["Label"].astype(str).str.strip()

# Keep only labels known to the saved encoder
known_labels = set(encoder.classes_)
keep = y.isin(known_labels)
X = X.loc[keep].reset_index(drop=True)
y = y.loc[keep].reset_index(drop=True)

y_encoded = encoder.transform(y)

print("Rows evaluated:", len(X))
print("Features used:", len(feature_names))
print("Model:", type(model).__name__)

# 5. Recreate the same holdout split used by training
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)

print("Test rows:", len(X_test))

# 6. Predict using the saved model (no training)
predictions = model.predict(X_test)

# 7. Overall accuracy
print("\n" + "=" * 60)
print("OVERALL ACCURACY")
print("=" * 60)

print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")

# 8. Per-class performance
print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print(classification_report(
    y_test,
    predictions,
    labels=np.arange(len(encoder.classes_)),
    target_names=encoder.classes_,
    zero_division=0
))

# 9. Confusion matrix
print("\n" + "=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

print("Class order:")
print(list(encoder.classes_))
print(confusion_matrix(
    y_test,
    predictions,
    labels=np.arange(len(encoder.classes_))
))

print("\nEvaluation completed.")
print("The saved model files were not overwritten.")

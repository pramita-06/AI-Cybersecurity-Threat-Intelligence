
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# --------------------------------------------------
# 1. File locations
# --------------------------------------------------

DATA_FILE = Path("data/prepared_dataset_new.csv")
MODEL_DIR = Path("models")

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load prepared dataset
# --------------------------------------------------

print("=" * 60)
print("AI CYBERSECURITY THREAT INTELLIGENCE")
print("RANDOM FOREST MODEL TRAINING")
print("=" * 60)

print("\nLoading dataset...")

if not DATA_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_FILE.resolve()}"
    )

df = pd.read_csv(DATA_FILE)

if "Label" not in df.columns:
    raise ValueError("The dataset does not contain a Label column.")

print("Dataset loaded successfully.")
print("Rows:", len(df))
print("Columns:", len(df.columns))


# --------------------------------------------------
# 3. Separate features and target
# --------------------------------------------------

X = df.drop(columns=["Label"])
y = df["Label"].astype(str).str.strip()

# Ensure all features are numeric
X = X.apply(pd.to_numeric, errors="coerce")
X = X.fillna(0)

# Remove infinite values if any remain
import numpy as np

X = X.replace([np.inf, -np.inf], 0)


# --------------------------------------------------
# 4. Encode attack labels
# --------------------------------------------------

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

print("\nAttack classes:")

for number, label in enumerate(label_encoder.classes_):
    print(number, "=", label)

print("\nClass counts:")
print(y.value_counts().to_string())


# --------------------------------------------------
# 5. Split dataset
# --------------------------------------------------

print("\nSplitting dataset...")

class_counts = pd.Series(y_encoded).value_counts()

# Stratification requires at least 2 samples per class
if class_counts.min() < 2:
    raise ValueError(
        "At least one class has fewer than 2 samples. "
        "More examples are needed for a stratified split."
    )

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\nTraining class counts:")
print(
    pd.Series(
        label_encoder.inverse_transform(y_train)
    ).value_counts().to_string()
)

print("\nTesting class counts:")
print(
    pd.Series(
        label_encoder.inverse_transform(y_test)
    ).value_counts().to_string()
)


# --------------------------------------------------
# 6. Create Random Forest model
# --------------------------------------------------

print("\nCreating Random Forest model...")

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)


# --------------------------------------------------
# 7. Train model
# --------------------------------------------------

print("\nTraining model. Please wait...")

model.fit(X_train, y_train)

print("\nModel training completed!")


# --------------------------------------------------
# 8. Make predictions
# --------------------------------------------------

print("\nGenerating predictions...")

y_pred = model.predict(X_test)


# --------------------------------------------------
# 9. Calculate evaluation metrics
# --------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)


# --------------------------------------------------
# 10. Display overall performance
# --------------------------------------------------

print("\n" + "=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")


# --------------------------------------------------
# 11. Classification report
# --------------------------------------------------

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        y_test,
        y_pred,
        labels=range(len(label_encoder.classes_)),
        target_names=label_encoder.classes_,
        zero_division=0
    )
)


# --------------------------------------------------
# 12. Confusion matrix
# --------------------------------------------------

print("\n" + "=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=range(len(label_encoder.classes_))
)

print("Class order:")
print(list(label_encoder.classes_))
print(cm)


# --------------------------------------------------
# 13. Feature importance
# --------------------------------------------------

print("\n" + "=" * 60)
print("TOP 10 IMPORTANT FEATURES")
print("=" * 60)

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print(feature_importance.head(10).to_string(index=False))


# --------------------------------------------------
# 14. Save trained model and supporting files
# --------------------------------------------------

model_path = MODEL_DIR / "threat_classifier.pkl"
encoder_path = MODEL_DIR / "label_encoder.pkl"
feature_path = MODEL_DIR / "feature_names.pkl"

joblib.dump(model, model_path)
joblib.dump(label_encoder, encoder_path)
joblib.dump(list(X.columns), feature_path)


# --------------------------------------------------
# 15. Final message
# --------------------------------------------------

print("\n" + "=" * 60)
print("MODEL SAVING COMPLETED")
print("=" * 60)

print("\nSaved files:")
print(model_path)
print(encoder_path)
print(feature_path)

print("\nRandom Forest training completed successfully!")

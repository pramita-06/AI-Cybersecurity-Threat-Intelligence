
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import ConfusionMatrixDisplay

from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold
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
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "prepared_dataset_new.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

df.columns = df.columns.str.strip()

print("Dataset loaded successfully!")
print("Original rows:", len(df))


# --------------------------------------------------
# 3. SELECT FEATURES
# --------------------------------------------------

if "Label" not in df.columns:
    raise ValueError("The dataset does not contain a Label column.")

X = df.drop(columns=["Label"]).copy()
y = df["Label"].astype(str).str.strip()

feature_names = X.columns.tolist()

# Convert features into numeric values
X = X.apply(pd.to_numeric, errors="coerce")

# Handle missing and infinite values
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(0)


# --------------------------------------------------
# 4. IDENTIFY DUPLICATE FEATURE GROUPS
# --------------------------------------------------

print("\nChecking duplicate feature combinations...")

# Give identical feature rows the same group ID
groups = pd.util.hash_pandas_object(
    X,
    index=False
).to_numpy()

# Find feature groups that have more than one label
group_labels = pd.DataFrame({
    "Group": groups,
    "Label": y.to_numpy()
})

conflicting_groups = (
    group_labels.groupby("Group")["Label"]
    .nunique()
)

conflicting_groups = conflicting_groups[
    conflicting_groups > 1
].index

# Remove all rows belonging to conflicting groups
valid_mask = ~np.isin(groups, conflicting_groups)

X = X.loc[valid_mask].reset_index(drop=True)
y = y.loc[valid_mask].reset_index(drop=True)
groups = groups[valid_mask]

print("Rows removed due to conflicting labels:",
      len(valid_mask) - valid_mask.sum())

print("Rows remaining:", len(X))
print("Unique feature groups:", len(np.unique(groups)))


# --------------------------------------------------
# 5. ENCODE LABELS
# --------------------------------------------------

encoder = LabelEncoder()

y_encoded = encoder.fit_transform(y)

print("\nThreat categories:")
print(list(encoder.classes_))


# --------------------------------------------------
# 6. GROUP-AWARE TRAIN-TEST SPLIT
# --------------------------------------------------

print("\nPerforming group-aware train-test split...")

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(X, y_encoded, groups)
)

X_train = X.iloc[train_indices]
X_test = X.iloc[test_indices]

y_train = y_encoded[train_indices]
y_test = y_encoded[test_indices]

train_groups = set(groups[train_indices])
test_groups = set(groups[test_indices])

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# Confirm no identical feature groups cross the split
overlap = train_groups.intersection(test_groups)

print("Overlapping feature groups:", len(overlap))

if len(overlap) != 0:
    raise ValueError("Data leakage detected! Stop training.")

print("Group separation verified!")


# --------------------------------------------------
# 7. TRAIN RANDOM FOREST
# --------------------------------------------------

print("\nTraining validated Random Forest model...")

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Training completed!")


# --------------------------------------------------
# 8. MAKE PREDICTIONS
# --------------------------------------------------

predictions = model.predict(X_test)


# --------------------------------------------------
# 9. EVALUATE MODEL
# --------------------------------------------------

accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test,
    predictions,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test,
    predictions,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test,
    predictions,
    average="weighted",
    zero_division=0
)

print("\n========================================")
print("VALIDATED RANDOM FOREST RESULTS")
print("========================================")

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        predictions,
        labels=np.arange(len(encoder.classes_)),
        target_names=encoder.classes_,
        zero_division=0
    )
)

print("\nCONFUSION MATRIX")

print(confusion_matrix(y_test, predictions))


# --------------------------------------------------
# 10. FEATURE IMPORTANCE
# --------------------------------------------------

importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTOP 10 IMPORTANT FEATURES")

print(importance.head(10).to_string(index=False))


# --------------------------------------------------
# 11. GENERATE MODEL PERFORMANCE REPORTS
# --------------------------------------------------

print("\nGenerating performance reports...")

# 1. Save overall performance metrics

metrics_df = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
    "Score": [accuracy, precision, recall, f1]
})

metrics_df.to_csv(
    REPORT_DIR / "performance_metrics.csv",
    index=False
)


# 2. Save classification report

class_report = classification_report(
    y_test,
    predictions,
    labels=np.arange(len(encoder.classes_)),
    target_names=encoder.classes_,
    output_dict=True,
    zero_division=0
)

class_report_df = pd.DataFrame(class_report).transpose()

class_report_df.to_csv(
    REPORT_DIR / "classification_report.csv"
)


# 3. Save confusion matrix

cm = confusion_matrix(
    y_test,
    predictions,
    labels=np.arange(len(encoder.classes_))
)

plt.figure(figsize=(12, 9))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=encoder.classes_,
    yticklabels=encoder.classes_
)

plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "confusion_matrix.png",
    dpi=300
)

plt.close()


# 4. Save feature importance graph

top_features = importance.head(10).sort_values(
    by="Importance",
    ascending=True
)

plt.figure(figsize=(10, 6))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.title("Top 10 Random Forest Feature Importances")
plt.xlabel("Importance Score")
plt.ylabel("Network Traffic Features")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "feature_importance.png",
    dpi=300
)

plt.close()


# 5. Save overall performance graph

plt.figure(figsize=(8, 5))

plt.bar(
    metrics_df["Metric"],
    metrics_df["Score"]
)

plt.ylim(0, 1.05)
plt.title("Random Forest Performance Metrics")
plt.ylabel("Score")
plt.xlabel("Evaluation Metrics")

for index, value in enumerate(metrics_df["Score"]):
    plt.text(
        index,
        value + 0.015,
        f"{value:.4f}",
        ha="center"
    )

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "performance_metrics.png",
    dpi=300
)

plt.close()


# 6. Save actual and predicted test labels

predictions_df = pd.DataFrame({
    "Actual_Label": encoder.inverse_transform(y_test),
    "Predicted_Label": encoder.inverse_transform(predictions)
})

predictions_df.to_csv(
    REPORT_DIR / "test_predictions.csv",
    index=False
)


# 7. Save training and testing statistics

dataset_stats = pd.DataFrame({
    "Category": [
        "Total cleaned records",
        "Training records",
        "Testing records",
        "Unique feature groups",
        "Overlapping feature groups"
    ],
    "Count": [
        len(X),
        len(X_train),
        len(X_test),
        len(np.unique(groups)),
        len(overlap)
    ]
})

dataset_stats.to_csv(
    REPORT_DIR / "dataset_statistics.csv",
    index=False
)

print("\nAll performance reports generated successfully!")
print("Reports saved in:", REPORT_DIR)



# --------------------------------------------------
# 11. SAVE VALIDATED MODEL SEPARATELY
# --------------------------------------------------

joblib.dump(
    model,
    MODEL_DIR / "threat_classifier_validated.pkl"
)

joblib.dump(
    encoder,
    MODEL_DIR / "label_encoder_validated.pkl"
)

joblib.dump(
    feature_names,
    MODEL_DIR / "feature_names_validated.pkl"
)

print("\n========================================")
print("VALIDATED MODEL SAVED SUCCESSFULLY!")
print("========================================")

print("Saved files:")
print("models/threat_classifier_validated.pkl")
print("models/label_encoder_validated.pkl")
print("models/feature_names_validated.pkl")

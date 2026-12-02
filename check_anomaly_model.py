
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

MODEL_DIR = Path("models")
DATA_FILE = Path("data/prepared_dataset.csv")

print("ANOMALY PREDICTION TEST")
print("=" * 45)

try:
    detector = joblib.load(MODEL_DIR / "anomaly_detector.pkl")
    scaler = joblib.load(MODEL_DIR / "anomaly_scaler.pkl")
    features = joblib.load(MODEL_DIR / "anomaly_features.pkl")

    df = pd.read_csv(DATA_FILE)

    missing = [col for col in features if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing features: {missing}")

    sample = df[features].head(10).copy()

    for column in sample.columns:
        sample[column] = pd.to_numeric(
            sample[column], errors="coerce"
        )

    sample = sample.replace([np.inf, -np.inf], np.nan).fillna(0)

    scaled = scaler.transform(sample)
    predictions = detector.predict(scaled)

    print("Records tested:", len(sample))
    print("Normal predictions:", int((predictions == 1).sum()))
    print("Anomaly predictions:", int((predictions == -1).sum()))

    print("\nIndividual results:")
    for i, prediction in enumerate(predictions, start=1):
        status = (
            "Potential Anomaly"
            if prediction == -1
            else "No Anomaly Flagged"
        )
        print(f"Record {i}: {status}")

    print("\nAnomaly prediction test completed successfully.")

except Exception as error:
    print("\nTEST FAILED")
    print(type(error).__name__ + ":", error)

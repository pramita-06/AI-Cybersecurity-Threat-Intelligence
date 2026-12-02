
import pandas as pd
import numpy as np
from pathlib import Path

from utils.preprocessing import SELECTED_FEATURES

file_path = Path(
    "data/Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv"
)

print("=" * 65)
print("INFILTRATION DATA CLEANING INVESTIGATION")
print("=" * 65)

# Read the column names and remove surrounding spaces
header = pd.read_csv(file_path, nrows=0)
clean_names = header.columns.str.strip()

# Find the original column names for required features
column_mapping = dict(zip(header.columns, clean_names))
required = SELECTED_FEATURES + ["Label"]

original_columns = [
    original
    for original, cleaned in column_mapping.items()
    if cleaned in required
]

# Read only the columns used by our model and the label
df = pd.read_csv(
    file_path,
    usecols=original_columns,
    low_memory=False
)

df.rename(columns=column_mapping, inplace=True)

# Select the original Infiltration rows before cleaning
labels = df["Label"].astype(str).str.strip()
infiltration = df.loc[labels == "Infiltration"].copy()

print("\nOriginal Infiltration rows:", len(infiltration))

# Check feature values before numeric conversion
for column in SELECTED_FEATURES:
    infiltration[column] = pd.to_numeric(
        infiltration[column],
        errors="coerce"
    )

# Count rows with missing or infinite feature values
features = infiltration[SELECTED_FEATURES]
finite_mask = np.isfinite(features.to_numpy(dtype=float)).all(axis=1)

print("Rows with all finite features:", int(finite_mask.sum()))
print("Rows with invalid or missing features:", int((~finite_mask).sum()))

print("\nRows usable after feature cleaning:", int(finite_mask.sum()))

print("\nInfiltration rows by source label:")
print(infiltration["Label"].value_counts(dropna=False))

print("\nInvestigation completed.")

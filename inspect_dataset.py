import pandas as pd
from pathlib import Path

# Location of our dataset folder
DATA_DIR = Path("data")

# Find all CSV files inside the data folder
csv_files = list(DATA_DIR.glob("*.csv"))

print("=" * 60)
print("AI CYBERSECURITY THREAT INTELLIGENCE")
print("CICIDS2017 DATASET INSPECTION")
print("=" * 60)

print(f"\nNumber of CSV files found: {len(csv_files)}")

for file in csv_files:
    print(f" - {file.name}")

# Stop if no CSV files were found
if not csv_files:
    print("\nERROR: No CSV files found inside the data folder.")
    exit()

# Inspect the first CSV file only
first_file = csv_files[0]

print("\n" + "=" * 60)
print("INSPECTING FIRST DATASET FILE")
print("=" * 60)

print(f"\nFile: {first_file.name}")

# Read only the first 1000 rows
df = pd.read_csv(first_file, nrows=1000)

print(f"\nRows loaded for inspection: {len(df)}")
print(f"Number of columns: {len(df.columns)}")

print("\nCOLUMN NAMES:")
print("-" * 60)

for column in df.columns:
    print(column)

print("\nDATA TYPES:")
print("-" * 60)

print(df.dtypes)

print("\nMISSING VALUES:")
print("-" * 60)

print(df.isnull().sum())

print("\nDUPLICATE ROWS:")
print("-" * 60)

print(df.duplicated().sum())

print("\nFIRST 5 ROWS:")
print("-" * 60)

print(df.head())

# Look for the label column
label_columns = [
    column for column in df.columns
    if "label" in column.lower()
]

print("\nPOSSIBLE LABEL COLUMNS:")
print("-" * 60)

print(label_columns)

# Display class distribution if a label column exists
if label_columns:

    label_column = label_columns[0]

    print(f"\nLABEL COLUMN: {label_column}")

    print("\nLABEL DISTRIBUTION:")
    print("-" * 60)

    print(df[label_column].value_counts())

print("\n" + "=" * 60)
print("INSPECTION COMPLETED")
print("=" * 60)
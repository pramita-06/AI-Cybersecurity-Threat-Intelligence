import pandas as pd
from pathlib import Path

DATA_DIR = Path("data")

csv_files = list(DATA_DIR.glob("*.csv"))

print("=" * 70)
print("CICIDS2017 - LABEL CHECK FOR ALL FILES")
print("=" * 70)

if not csv_files:
    print("ERROR: No CSV files found.")
    exit()

for file in csv_files:

    print("\n" + "-" * 70)
    print(f"FILE: {file.name}")
    print("-" * 70)

    try:
        # Read only the Label column
        df = pd.read_csv(
            file,
            usecols=lambda column: column.strip().lower() == "label"
        )

        # Remove spaces around labels
        df.columns = df.columns.str.strip()

        # Clean label values
        df["Label"] = df["Label"].astype(str).str.strip()

        print("\nNumber of rows:", len(df))

        print("\nLabels found:")

        print(df["Label"].value_counts())

    except Exception as e:
        print("ERROR:", e)

print("\n" + "=" * 70)
print("LABEL CHECK COMPLETED")
print("=" * 70)

import pandas as pd
from pathlib import Path

DATA_DIR = Path("data")

print("=" * 65)
print("CHECKING INFILTRATION IN ORIGINAL CICIDS2017 FILES")
print("=" * 65)

csv_files = [
    file for file in DATA_DIR.glob("*.csv")
    if file.name != "prepared_dataset.csv"
]

for file in csv_files:
    print(f"\nFile: {file.name}")

    try:
        # Read only the Label column
        header = pd.read_csv(file, nrows=0)
        label_column = next(
            (col for col in header.columns
             if col.strip() == "Label"),
            None
        )

        if label_column is None:
            print("Label column not found.")
            continue

        labels = pd.read_csv(
            file,
            usecols=[label_column],
            low_memory=False
        )

        labels.columns = labels.columns.str.strip()
        labels["Label"] = labels["Label"].astype(str).str.strip()

        infiltration_count = (
            labels["Label"] == "Infiltration"
        ).sum()

        print("Total source rows:", len(labels))
        print("Infiltration rows:", infiltration_count)

    except Exception as error:
        print("Could not inspect file:", error)

print("\nSource-data inspection completed.")

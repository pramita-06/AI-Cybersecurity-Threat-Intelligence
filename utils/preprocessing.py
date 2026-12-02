
import pandas as pd
import numpy as np
from pathlib import Path


# --------------------------------------------------
# 1. Dataset location
# --------------------------------------------------

DATA_DIR = Path("data")


# --------------------------------------------------
# 2. Features selected for the ML model
# --------------------------------------------------

SELECTED_FEATURES = [
    "Destination Port",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Fwd Packet Length Mean",
    "Bwd Packet Length Mean",
    "Packet Length Mean",
    "Packet Length Std",
    "FIN Flag Count",
    "SYN Flag Count",
    "RST Flag Count",
    "ACK Flag Count",
    "Average Packet Size",
    "Subflow Fwd Packets",
    "Subflow Bwd Packets",
    "Init_Win_bytes_forward"
]


# --------------------------------------------------
# 3. Simplify attack labels
# --------------------------------------------------

def simplify_label(label):
    label = str(label).strip()

    if label == "BENIGN":
        return "BENIGN"
    if label == "DDoS":
        return "DDoS"
    if label.startswith("DoS"):
        return "DoS"
    if label == "PortScan":
        return "PortScan"
    if label == "Bot":
        return "Bot"
    if label.startswith("Web Attack"):
        return "Web Attack"
    if label in ["FTP-Patator", "SSH-Patator"]:
        return "Brute Force"
    if label == "Infiltration":
        return "Infiltration"
    if label == "Heartbleed":
        return "Heartbleed"

    return "Other Attack"


# --------------------------------------------------
# 4. Process one CSV file
# --------------------------------------------------

def process_file(file_path, samples_per_file=20000):

    print("\nProcessing:", file_path.name)

    # Read the CSV header
    header = pd.read_csv(file_path, nrows=0)

    # Remove spaces from column names
    clean_columns = header.columns.str.strip()

    column_mapping = dict(zip(header.columns, clean_columns))

    required_columns = SELECTED_FEATURES + ["Label"]

    missing_columns = [
        column for column in required_columns
        if column not in clean_columns
    ]

    if missing_columns:
        raise ValueError(
            "Required columns are missing: "
            + ", ".join(missing_columns)
        )

    # Read only the columns required by the model
    original_columns = [
        original
        for original, cleaned in column_mapping.items()
        if cleaned in required_columns
    ]

    df = pd.read_csv(
        file_path,
        usecols=original_columns,
        low_memory=False
    )

    # Clean column names
    df.rename(columns=column_mapping, inplace=True)

    print("Original rows:", len(df))

    # Convert selected features to numbers
    for column in SELECTED_FEATURES:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Replace infinity with missing values
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    # Remove records with negative Flow Duration
    before_duration_cleaning = len(df)
    df = df[df["Flow Duration"] >= 0].copy()
    removed_negative_duration = before_duration_cleaning - len(df)
    print("Rows removed because of negative Flow Duration:",
      removed_negative_duration)

    # Remove rows with invalid feature values
    before_cleaning = len(df)
    df.dropna(subset=SELECTED_FEATURES, inplace=True)

    removed_rows = before_cleaning - len(df)

    print("Rows removed because of invalid values:", removed_rows)

    # Simplify labels
    df["Label"] = df["Label"].apply(simplify_label)

    # Preserve attack samples while limiting benign samples
    if len(df) > samples_per_file:

        attack_rows = df[df["Label"] != "BENIGN"]
        benign_rows = df[df["Label"] == "BENIGN"]

        remaining_slots = max(
            0,
            samples_per_file - len(attack_rows)
        )

        if len(benign_rows) > remaining_slots:
            benign_rows = benign_rows.sample(
                n=remaining_slots,
                random_state=42
            )

        df = pd.concat(
            [attack_rows, benign_rows],
            ignore_index=True
        )

        df = df.sample(
            frac=1,
            random_state=42
        ).reset_index(drop=True)

    print("Final rows:", len(df))
    print("Labels in this file:")
    print(df["Label"].value_counts().to_string())

    # IMPORTANT: Return the processed DataFrame
    return df


# --------------------------------------------------
# 5. Process all source CSV files
# --------------------------------------------------

def create_dataset():

    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {DATA_DIR.resolve()}"
        )

    # Exclude generated files and test files
    excluded_files = {
        "prepared_dataset.csv",
        "prepared_dataset_new.csv",
        "empty_test.csv"
    }
    csv_files = sorted([
        file for file in DATA_DIR.glob("*.csv")
        if file.name not in excluded_files
    ])

    if not csv_files:
        raise FileNotFoundError(
            "No source CSV files found in the data folder."
        )

    all_data = []

    print("=" * 60)
    print("CICIDS2017 DATA PREPROCESSING")
    print("=" * 60)
    print("Number of source CSV files:", len(csv_files))

    for file in csv_files:
        try:
            df = process_file(
                file,
                samples_per_file=20000
            )

            if isinstance(df, pd.DataFrame) and not df.empty:
                all_data.append(df)

        except Exception as error:
            print(f"\nCould not process {file.name}: {error}")

    # Stop if no files were processed successfully
    if not all_data:
        raise RuntimeError(
            "No valid dataset files were processed. "
            "Check the errors printed above."
        )

    # Combine all processed DataFrames
    final_df = pd.concat(
        all_data,
        ignore_index=True
    )

    # Shuffle the combined dataset
    final_df = final_df.sample(
        frac=1,
        random_state=42
    ).reset_index(drop=True)

    # Save the prepared dataset
    output_path = DATA_DIR / "prepared_dataset_new.csv"

    final_df.to_csv(
        output_path,
        index=False
    )

    print("\n" + "=" * 60)
    print("DATASET PREPARATION COMPLETED")
    print("=" * 60)

    print("Final number of rows:", len(final_df))
    print("Final number of columns:", len(final_df.columns))
    print("\nFinal label distribution:")
    print(final_df["Label"].value_counts().to_string())

    print("\nPrepared dataset saved at:")
    print(output_path.resolve())


# --------------------------------------------------
# 6. Start program
# --------------------------------------------------

if __name__ == "__main__":
    create_dataset()

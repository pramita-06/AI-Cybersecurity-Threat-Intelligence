
from pathlib import Path
import pandas as pd

negative_duration = 0
negative_bytes = 0
negative_packets = 0
negative_rates_with_valid_duration = 0

required_columns = {
    "Flow Duration",
    "Flow Bytes/s",
    "Flow Packets/s"
}

for file in Path("data").glob("*.csv"):

    if "prepared_dataset" in file.name:
        continue

    print("Checking:", file.name)

    file_skipped = False

    for chunk in pd.read_csv(file, chunksize=100000, low_memory=False):

        chunk.columns = chunk.columns.str.strip()

        if not required_columns.issubset(chunk.columns):
            print("Skipped: Required columns missing")
            file_skipped = True
            break

        duration = pd.to_numeric(
            chunk["Flow Duration"], errors="coerce"
        )

        bytes_rate = pd.to_numeric(
            chunk["Flow Bytes/s"], errors="coerce"
        )

        packets_rate = pd.to_numeric(
            chunk["Flow Packets/s"], errors="coerce"
        )

        negative_duration += (duration < 0).sum()
        negative_bytes += (bytes_rate < 0).sum()
        negative_packets += (packets_rate < 0).sum()

        negative_rates_with_valid_duration += (
            (duration >= 0) &
            ((bytes_rate < 0) | (packets_rate < 0))
        ).sum()

print("\nFINAL DATA QUALITY CHECK")
print("Negative Flow Duration:", negative_duration)
print("Negative Flow Bytes/s:", negative_bytes)
print("Negative Flow Packets/s:", negative_packets)
print("Negative rates with valid duration:", negative_rates_with_valid_duration)

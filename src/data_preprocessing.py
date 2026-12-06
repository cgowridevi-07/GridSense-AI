
import pandas as pd
import numpy as np
import requests
import zipfile
import matplotlib.pyplot as plt

from pathlib import Path
from io import BytesIO

# ==========================================
# GRIDSENSE AI - DATA PREPROCESSING PIPELINE
# ==========================================

print("=" * 65)
print("       GRIDSENSE AI - DATA PREPROCESSING")
print("=" * 65)

# Project directories
PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "outputs"

DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

ZIP_PATH = DATA_DIR / "electricity_dataset.zip"
RAW_PATH = DATA_DIR / "household_power_consumption.txt"
PROCESSED_PATH = DATA_DIR / "electricity_hourly.csv"

# Official UCI dataset
DATA_URL = (
    "https://archive.ics.uci.edu/static/public/235/"
    "individual+household+electric+power+consumption.zip"
)

# ------------------------------------------
# 1. DOWNLOAD DATASET
# ------------------------------------------

if not RAW_PATH.exists():

    print("\nDownloading UCI electricity dataset...")

    response = requests.get(
        DATA_URL,
        timeout=(30, 180)
    )

    response.raise_for_status()

    ZIP_PATH.write_bytes(response.content)

    print("Download completed!")

    # Extract dataset
    print("Extracting dataset...")

    with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:

        matching_files = [
            name for name in zip_ref.namelist()
            if name.endswith("household_power_consumption.txt")
        ]

        if not matching_files:
            raise FileNotFoundError(
                "Dataset text file not found inside ZIP."
            )

        with zip_ref.open(matching_files[0]) as source:
            RAW_PATH.write_bytes(source.read())

    print("Dataset extracted successfully!")

else:
    print("\nExisting raw dataset found. Skipping download.")

# ------------------------------------------
# 2. LOAD DATASET
# ------------------------------------------

print("\nLoading raw dataset...")

df = pd.read_csv(
    RAW_PATH,
    sep=";",
    na_values=["?"],
    low_memory=False
)

print("Original dataset shape:", df.shape)

# ------------------------------------------
# 3. DATETIME PROCESSING
# ------------------------------------------

print("\nProcessing timestamps...")

df["Datetime"] = pd.to_datetime(
    df["Date"] + " " + df["Time"],
    format="%d/%m/%Y %H:%M:%S",
    errors="coerce"
)

df.drop(
    columns=["Date", "Time"],
    inplace=True
)

df.dropna(subset=["Datetime"], inplace=True)

df.set_index("Datetime", inplace=True)

df.sort_index(inplace=True)

# ------------------------------------------
# 4. NUMERIC CONVERSION
# ------------------------------------------

print("Converting measurements to numeric...")

for column in df.columns:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

# ------------------------------------------
# 5. DATA QUALITY ANALYSIS
# ------------------------------------------

print("\nDATA QUALITY REPORT")
print("-" * 45)

print("Missing values before cleaning:")
print(df.isnull().sum())

print("\nDuplicate timestamps:", df.index.duplicated().sum())

# Remove duplicate timestamps
df = df[~df.index.duplicated(keep="first")]

# ------------------------------------------
# 6. HOURLY RESAMPLING
# ------------------------------------------

print("\nConverting minute-level data into hourly data...")

hourly = df.resample("h").mean()

print("Hourly dataset shape:", hourly.shape)

# ------------------------------------------
# 7. MISSING VALUE HANDLING
# ------------------------------------------

print("\nHandling missing hourly observations...")

missing_before = hourly.isnull().sum()

# Interpolate only short gaps
hourly = hourly.interpolate(
    method="time",
    limit=3,
    limit_direction="both"
)

# Keep rows where target is available
hourly = hourly.dropna(
    subset=["Global_active_power"]
)

print("Missing values before interpolation:")
print(missing_before)

print("\nMissing values after cleaning:")
print(hourly.isnull().sum())

# ------------------------------------------
# 8. SAVE PROCESSED DATASET
# ------------------------------------------

hourly.to_csv(PROCESSED_PATH)

print("\nProcessed dataset saved:")
print(PROCESSED_PATH)

# ------------------------------------------
# 9. DATASET SUMMARY
# ------------------------------------------

print("\nFINAL DATASET SUMMARY")
print("=" * 45)

print("Total hourly records:", len(hourly))
print("Total features:", len(hourly.columns))
print("Start date:", hourly.index.min())
print("End date:", hourly.index.max())

print("\nStatistical summary:")

print(
    hourly["Global_active_power"].describe()
)

# ------------------------------------------
# 10. VISUALIZE ELECTRICITY CONSUMPTION
# ------------------------------------------

plt.figure(figsize=(15, 6))

plt.plot(
    hourly.index,
    hourly["Global_active_power"],
    linewidth=0.6
)

plt.title(
    "GridSense AI - Hourly Electricity Consumption",
    fontsize=16
)

plt.xlabel("Date")
plt.ylabel("Global Active Power (kW)")

plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "electricity_consumption.png",
    dpi=300
)

plt.show()

print("\n" + "=" * 65)
print("DATA PREPROCESSING COMPLETED SUCCESSFULLY!")
print("=" * 65)

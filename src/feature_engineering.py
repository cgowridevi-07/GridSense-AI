
from pathlib import Path
import numpy as np
import pandas as pd

# ---------------------------------
# 1. PROJECT PATHS
# ---------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "electricity_hourly.csv"
OUTPUT_PATH = BASE_DIR / "data" / "electricity_features.csv"
REPORT_PATH = BASE_DIR / "outputs" / "feature_report.txt"

TARGET = "Global_active_power"

print("\nGRID SENSE AI")
print("ADVANCED FEATURE ENGINEERING")
print("-" * 50)

# ---------------------------------
# 2. LOAD DATA
# ---------------------------------

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}. "
        "Run data_preprocessing.py first."
    )

df = pd.read_csv(DATA_PATH, parse_dates=["Datetime"])
df = df.set_index("Datetime").sort_index()

if TARGET not in df.columns:
    raise ValueError(f"Target column {TARGET} is missing.")

df = df[~df.index.duplicated(keep="first")]

# Ensure continuous hourly timeline
full_index = pd.date_range(
    start=df.index.min().floor("h"),
    end=df.index.max().floor("h"),
    freq="h"
)

df = df.reindex(full_index)
df.index.name = "Datetime"

# Interpolate only short gaps in the target
df[TARGET] = df[TARGET].interpolate(
    method="time",
    limit=3,
    limit_direction="both"
)

df = df.dropna(subset=[TARGET])

print("Loaded records:", len(df))
print("Date range:", df.index.min(), "to", df.index.max())

# ---------------------------------
# 3. TIME-BASED FEATURES
# ---------------------------------

features = pd.DataFrame(index=df.index)

features["hour"] = df.index.hour
features["day"] = df.index.day
features["day_of_week"] = df.index.dayofweek
features["month"] = df.index.month
features["day_of_year"] = df.index.dayofyear
features["week_of_year"] = df.index.isocalendar().week.astype(int)
features["is_weekend"] = (
    df.index.dayofweek >= 5
).astype(int)

# ---------------------------------
# 4. CYCLICAL FEATURES
# ---------------------------------

features["hour_sin"] = np.sin(
    2 * np.pi * features["hour"] / 24
)
features["hour_cos"] = np.cos(
    2 * np.pi * features["hour"] / 24
)

features["day_sin"] = np.sin(
    2 * np.pi * features["day_of_week"] / 7
)
features["day_cos"] = np.cos(
    2 * np.pi * features["day_of_week"] / 7
)

features["month_sin"] = np.sin(
    2 * np.pi * features["month"] / 12
)
features["month_cos"] = np.cos(
    2 * np.pi * features["month"] / 12
)

# ---------------------------------
# 5. LAG FEATURES
# ---------------------------------

lag_values = [1, 2, 3, 6, 12, 24, 48, 168]

for lag in lag_values:
    features[f"lag_{lag}"] = df[TARGET].shift(lag)

# ---------------------------------
# 6. ROLLING FEATURES
# Use past observations only
# ---------------------------------

previous_consumption = df[TARGET].shift(1)

for window in [24, 168]:

    features[f"rolling_mean_{window}"] = (
        previous_consumption
        .rolling(window=window)
        .mean()
    )

    features[f"rolling_std_{window}"] = (
        previous_consumption
        .rolling(window=window)
        .std()
    )

    features[f"rolling_min_{window}"] = (
        previous_consumption
        .rolling(window=window)
        .min()
    )

    features[f"rolling_max_{window}"] = (
        previous_consumption
        .rolling(window=window)
        .max()
    )

# ---------------------------------
# 7. COMBINE FEATURES AND TARGET
# ---------------------------------

dataset = features.copy()
dataset[TARGET] = df[TARGET]

# Remove rows without sufficient historical information
dataset = dataset.replace([np.inf, -np.inf], np.nan)
dataset = dataset.dropna()

# ---------------------------------
# 8. SAVE ENGINEERED DATASET
# ---------------------------------

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

dataset.to_csv(OUTPUT_PATH, index_label="Datetime")

# ---------------------------------
# 9. CHRONOLOGICAL DATA SUMMARY
# ---------------------------------

total = len(dataset)

train_end = int(total * 0.70)
validation_end = int(total * 0.85)

report = f"""
GRID SENSE AI - FEATURE ENGINEERING REPORT

Total engineered records: {total}
Total features: {len(features.columns)}

Training records (70%): {train_end}
Validation records (15%): {validation_end - train_end}
Testing records (15%): {total - validation_end}

First timestamp: {dataset.index.min()}
Last timestamp: {dataset.index.max()}

Target column: {TARGET}

Lag features:
{lag_values}

Rolling windows:
24 hours and 168 hours

Feature columns:
{list(features.columns)}

Output file:
{OUTPUT_PATH}
"""

REPORT_PATH.write_text(report, encoding="utf-8")

# ---------------------------------
# 10. FINAL RESULTS
# ---------------------------------

print("\nFEATURE ENGINEERING COMPLETED!")
print("-" * 50)

print("Total records:", total)
print("Total input features:", len(features.columns))

print("\nDataset shape:", dataset.shape)

print("\nFirst five records:")
print(dataset.head())

print("\nSaved dataset:", OUTPUT_PATH)
print("Saved report:", REPORT_PATH)

print("\nGRID SENSE AI - STAGE 5 SUCCESS!")

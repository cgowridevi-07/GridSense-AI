
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

# ==========================================
# GRIDSENSE AI - ADVANCED TIME SERIES EDA
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_DIR / "data" / "electricity_hourly.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

print("=" * 60)
print("       GRIDSENSE AI - ADVANCED EDA")
print("=" * 60)

# 1. LOAD DATA
df = pd.read_csv(
    DATA_PATH,
    parse_dates=["Datetime"],
    index_col="Datetime"
)

df = df.sort_index()

target = df["Global_active_power"]

print("\nDataset shape:", df.shape)
print("Start date:", df.index.min())
print("End date:", df.index.max())

# 2. DESCRIPTIVE STATISTICS

print("\nDESCRIPTIVE STATISTICS")
print(target.describe())

# 3. OVERALL TREND

plt.figure(figsize=(16, 6))

plt.plot(
    target.index,
    target,
    linewidth=0.5
)

plt.title("Electricity Consumption - Historical Trend")
plt.xlabel("Date")
plt.ylabel("Global Active Power (kW)")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "01_historical_trend.png", dpi=300)
plt.show()

# 4. DAILY PATTERN

hourly_pattern = target.groupby(target.index.hour).mean()

plt.figure(figsize=(12, 5))
sns.lineplot(x=hourly_pattern.index, y=hourly_pattern.values)

plt.title("Average Electricity Consumption by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Average Power (kW)")
plt.xticks(range(24))
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "02_hourly_pattern.png", dpi=300)
plt.show()

# 5. WEEKLY PATTERN

weekly_pattern = target.groupby(target.index.dayofweek).mean()

plt.figure(figsize=(12, 5))

sns.barplot(
    x=["Monday", "Tuesday", "Wednesday",
       "Thursday", "Friday", "Saturday", "Sunday"],
    y=weekly_pattern.values
)

plt.title("Average Electricity Consumption by Weekday")
plt.xlabel("Day")
plt.ylabel("Average Power (kW)")
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "03_weekly_pattern.png", dpi=300)
plt.show()

# 6. MONTHLY PATTERN

monthly_pattern = target.groupby(target.index.month).mean()

plt.figure(figsize=(12, 5))

sns.barplot(
    x=monthly_pattern.index,
    y=monthly_pattern.values
)

plt.title("Average Electricity Consumption by Month")
plt.xlabel("Month")
plt.ylabel("Average Power (kW)")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "04_monthly_pattern.png", dpi=300)
plt.show()

# 7. ROLLING STATISTICS

rolling_mean_24 = target.rolling(24).mean()
rolling_mean_168 = target.rolling(168).mean()

plt.figure(figsize=(16, 6))

plt.plot(target.tail(24 * 30), label="Actual", alpha=0.5)
plt.plot(
    rolling_mean_24.tail(24 * 30),
    label="24-hour Rolling Mean"
)
plt.plot(
    rolling_mean_168.tail(24 * 30),
    label="168-hour Rolling Mean"
)

plt.title("Rolling Average Analysis")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "05_rolling_statistics.png", dpi=300)
plt.show()

# 8. SEASONAL DECOMPOSITION

print("\nPerforming seasonal decomposition...")

decomposition_data = target.tail(24 * 90)

decomposition = seasonal_decompose(
    decomposition_data,
    model="additive",
    period=24,
    extrapolate_trend="freq"
)

fig = decomposition.plot()
fig.set_size_inches(15, 10)
fig.suptitle("Time-Series Seasonal Decomposition", y=1.02)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "06_seasonal_decomposition.png", dpi=300)
plt.show()

# 9. DISTRIBUTION ANALYSIS

plt.figure(figsize=(12, 5))

sns.histplot(target, bins=60, kde=True)

plt.title("Electricity Consumption Distribution")
plt.xlabel("Global Active Power (kW)")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "07_distribution.png", dpi=300)
plt.show()

# 10. CORRELATION ANALYSIS

plt.figure(figsize=(12, 8))

sns.heatmap(
    df.select_dtypes(include=np.number).corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation Matrix")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "08_correlation.png", dpi=300)
plt.show()

# 11. STATIONARITY TEST

print("\nAUGMENTED DICKEY-FULLER TEST")

sample = target.dropna()

if len(sample) > 10000:
    sample = sample.iloc[::max(1, len(sample) // 10000)]

adf_result = adfuller(sample)

print("ADF Statistic:", adf_result[0])
print("P-value:", adf_result[1])

if adf_result[1] <= 0.05:
    print("Result: Evidence of stationarity")
else:
    print("Result: Evidence of non-stationarity")

# 12. AUTOCORRELATION

fig, axes = plt.subplots(2, 1, figsize=(14, 9))

plot_acf(
    target.dropna().iloc[-500:],
    lags=72,
    ax=axes[0]
)

plot_pacf(
    target.dropna().iloc[-500:],
    lags=48,
    ax=axes[1],
    method="ywm"
)

axes[0].set_title("Autocorrelation Function")
axes[1].set_title("Partial Autocorrelation Function")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "09_autocorrelation.png", dpi=300)
plt.show()

# 13. OUTLIER ANALYSIS

Q1 = target.quantile(0.25)
Q3 = target.quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

outliers = target[
    (target < lower_limit) |
    (target > upper_limit)
]

print("\nOUTLIER ANALYSIS")
print("Lower limit:", lower_limit)
print("Upper limit:", upper_limit)
print("Potential outliers:", len(outliers))

plt.figure(figsize=(12, 5))

sns.boxplot(x=target)

plt.title("Electricity Consumption Outlier Analysis")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "10_outlier_analysis.png", dpi=300)
plt.show()

# 14. SAVE EDA SUMMARY

summary = pd.DataFrame({
    "Metric": [
        "Total observations",
        "Average consumption",
        "Maximum consumption",
        "Minimum consumption",
        "Standard deviation",
        "Potential outliers",
        "ADF statistic",
        "ADF p-value"
    ],
    "Value": [
        len(target),
        target.mean(),
        target.max(),
        target.min(),
        target.std(),
        len(outliers),
        adf_result[0],
        adf_result[1]
    ]
})

summary.to_csv(
    OUTPUT_DIR / "eda_summary.csv",
    index=False
)

print("\nEDA SUMMARY")
print(summary.to_string(index=False))

print("\nAll EDA charts and reports saved successfully!")

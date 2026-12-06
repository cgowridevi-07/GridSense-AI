
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import IsolationForest

# ------------------------------------
# 1. PROJECT PATHS
# ------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "electricity_features.csv"
MODEL_PATH = BASE_DIR / "models" / "best_electricity_model.pkl"

OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

TARGET = "Global_active_power"

print("\nGRID SENSE AI")
print("FORECASTING AND ANOMALY DETECTION")
print("=" * 55)

# ------------------------------------
# 2. LOAD DATA AND MODEL
# ------------------------------------

df = pd.read_csv(DATA_PATH, parse_dates=["Datetime"])
df = df.set_index("Datetime").sort_index()

model = joblib.load(MODEL_PATH)

X = df.drop(columns=[TARGET]).select_dtypes(include=[np.number])
y = df[TARGET]

# ------------------------------------
# 3. GENERATE TEST PREDICTIONS
# ------------------------------------

total = len(df)
train_end = int(total * 0.70)
val_end = int(total * 0.85)

X_test = X.iloc[val_end:]
y_test = y.iloc[val_end:]

predictions = model.predict(X_test)

comparison = pd.DataFrame({
    "Actual": y_test,
    "Predicted": predictions
}, index=y_test.index)

comparison["Residual"] = (
    comparison["Actual"] - comparison["Predicted"]
)

comparison.to_csv(
    OUTPUT_DIR / "forecast_test_comparison.csv",
    index_label="Datetime"
)

# ------------------------------------
# 4. ANOMALY DETECTION
# ------------------------------------

print("\nRunning Isolation Forest...")

anomaly_features = df[
    ["Global_active_power", "hour", "day_of_week", "month"]
].copy()

detector = IsolationForest(
    n_estimators=200,
    contamination=0.02,
    random_state=42
)

anomaly_labels = detector.fit_predict(anomaly_features)

df["Anomaly"] = (anomaly_labels == -1).astype(int)

anomaly_report = df[df["Anomaly"] == 1].copy()

anomaly_report.to_csv(
    OUTPUT_DIR / "electricity_anomaly_report.csv",
    index_label="Datetime"
)

print("Anomalies detected:", len(anomaly_report))

# ------------------------------------
# 5. ANOMALY SUMMARY
# ------------------------------------

anomaly_summary = pd.DataFrame({
    "Total Records": [len(df)],
    "Anomalies": [len(anomaly_report)],
    "Normal Records": [len(df) - len(anomaly_report)],
    "Anomaly Percentage": [
        len(anomaly_report) / len(df) * 100
    ]
})

anomaly_summary.to_csv(
    OUTPUT_DIR / "anomaly_summary.csv",
    index=False
)

# ------------------------------------
# 6. ACTUAL VS PREDICTED GRAPH
# ------------------------------------

plt.figure(figsize=(15, 6))

comparison_plot = comparison.tail(24 * 14)

plt.plot(
    comparison_plot.index,
    comparison_plot["Actual"],
    label="Actual Consumption"
)

plt.plot(
    comparison_plot.index,
    comparison_plot["Predicted"],
    label="Predicted Consumption"
)

plt.title("GridSense AI - Actual vs Predicted Consumption")
plt.xlabel("Date")
plt.ylabel("Global Active Power (kW)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "actual_vs_predicted.png",
    dpi=200
)

plt.close()

# ------------------------------------
# 7. ANOMALY GRAPH
# ------------------------------------

plot_data = df.tail(24 * 30)

plt.figure(figsize=(15, 6))

normal_data = plot_data[plot_data["Anomaly"] == 0]
abnormal_data = plot_data[plot_data["Anomaly"] == 1]

plt.plot(
    plot_data.index,
    plot_data[TARGET],
    label="Electricity Consumption",
    alpha=0.7
)

plt.scatter(
    abnormal_data.index,
    abnormal_data[TARGET],
    label="Detected Anomaly",
    color="red",
    s=18
)

plt.title("GridSense AI - Electricity Anomaly Detection")
plt.xlabel("Date")
plt.ylabel("Global Active Power (kW)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "anomaly_detection.png",
    dpi=200
)

plt.close()

# ------------------------------------
# 8. RECURSIVE 7-DAY FORECAST
# ------------------------------------

print("\nGenerating 7-day forecast...")

history = df[TARGET].copy()
last_time = history.index[-1]

feature_columns = list(X.columns)
future_results = []

for step in range(1, 24 * 7 + 1):

    next_time = last_time + pd.Timedelta(hours=step)

    row = {}

    # Time features
    row["hour"] = next_time.hour
    row["day"] = next_time.day
    row["day_of_week"] = next_time.dayofweek
    row["month"] = next_time.month
    row["day_of_year"] = next_time.dayofyear
    row["week_of_year"] = int(next_time.isocalendar().week)
    row["is_weekend"] = int(next_time.dayofweek >= 5)

    # Cyclical features
    row["hour_sin"] = np.sin(2 * np.pi * next_time.hour / 24)
    row["hour_cos"] = np.cos(2 * np.pi * next_time.hour / 24)

    row["day_sin"] = np.sin(2 * np.pi * next_time.dayofweek / 7)
    row["day_cos"] = np.cos(2 * np.pi * next_time.dayofweek / 7)

    row["month_sin"] = np.sin(2 * np.pi * next_time.month / 12)
    row["month_cos"] = np.cos(2 * np.pi * next_time.month / 12)

    # Lag features
    for lag in [1, 2, 3, 6, 12, 24, 48, 168]:
        row[f"lag_{lag}"] = history.iloc[-lag]

    # Rolling features
    for window in [24, 168]:

        previous = history.iloc[-window:]

        row[f"rolling_mean_{window}"] = previous.mean()
        row[f"rolling_std_{window}"] = previous.std()
        row[f"rolling_min_{window}"] = previous.min()
        row[f"rolling_max_{window}"] = previous.max()

    input_row = pd.DataFrame(
        [row],
        columns=feature_columns
    )

    prediction = float(model.predict(input_row)[0])

    prediction = max(0.0, prediction)

    future_results.append({
        "Datetime": next_time,
        "Forecast_Consumption": prediction
    })

    history.loc[next_time] = prediction

forecast = pd.DataFrame(future_results)

forecast.to_csv(
    OUTPUT_DIR / "7_day_electricity_forecast.csv",
    index=False
)

# ------------------------------------
# 9. FORECAST GRAPH
# ------------------------------------

plt.figure(figsize=(15, 6))

plt.plot(
    forecast["Datetime"],
    forecast["Forecast_Consumption"],
    label="7-Day Forecast"
)

plt.title("GridSense AI - Future Electricity Forecast")
plt.xlabel("Date")
plt.ylabel("Predicted Global Active Power (kW)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "7_day_forecast.png",
    dpi=200
)

plt.close()

# ------------------------------------
# 10. FINAL SUMMARY
# ------------------------------------

print("\nSTAGE 7 COMPLETED!")
print("-" * 55)

print("Forecast horizon: 7 days")
print("Forecast records:", len(forecast))
print("Anomalies:", len(anomaly_report))

print("\nAverage forecast consumption:",
      round(forecast["Forecast_Consumption"].mean(), 4))

print("\nGenerated files:")
print("1. 7_day_electricity_forecast.csv")
print("2. electricity_anomaly_report.csv")
print("3. anomaly_summary.csv")
print("4. forecast_test_comparison.csv")
print("5. actual_vs_predicted.png")
print("6. anomaly_detection.png")
print("7. 7_day_forecast.png")

print("\nGRID SENSE AI - STAGE 7 SUCCESS!")

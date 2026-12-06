
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================
# GRIDSENSE AI - FINAL MODEL EVALUATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "outputs"

PREDICTION_FILE = OUTPUT_DIR / "forecast_test_comparison.csv"

if not PREDICTION_FILE.exists():
    raise FileNotFoundError(
        f"Prediction file not found: {PREDICTION_FILE}"
    )

df = pd.read_csv(PREDICTION_FILE)

required_columns = ["Actual", "Predicted"]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(
            f"Missing column '{column}'. "
            f"Available columns: {list(df.columns)}"
        )

df["Actual"] = pd.to_numeric(df["Actual"], errors="coerce")
df["Predicted"] = pd.to_numeric(
    df["Predicted"], errors="coerce"
)

df = df.dropna(subset=["Actual", "Predicted"]).copy()

if len(df) < 2:
    raise ValueError("At least two valid prediction rows are required.")

# ==========================================
# CALCULATE TEST METRICS
# ==========================================

actual = df["Actual"]
predicted = df["Predicted"]

mae = mean_absolute_error(actual, predicted)

rmse = np.sqrt(
    mean_squared_error(actual, predicted)
)

r2 = r2_score(actual, predicted)

metrics = pd.DataFrame({
    "Metric": ["MAE", "RMSE", "R2", "Test Records"],
    "Value": [mae, rmse, r2, len(df)]
})

print("\nGRIDSENSE AI - FINAL TEST EVALUATION")
print("=" * 45)
print(metrics.to_string(index=False))

metrics.to_csv(
    OUTPUT_DIR / "test_metrics.csv",
    index=False
)

# ==========================================
# RESIDUAL ANALYSIS
# ==========================================

df["Residual"] = df["Actual"] - df["Predicted"]
df["Absolute_Error"] = df["Residual"].abs()

df.to_csv(
    OUTPUT_DIR / "test_predictions_with_residuals.csv",
    index=False
)

# ==========================================
# PLOT 1: ACTUAL VS PREDICTED SCATTER
# ==========================================

plt.figure(figsize=(9, 6))

plt.scatter(
    actual,
    predicted,
    alpha=0.4,
    label="Predictions"
)

lower = min(actual.min(), predicted.min())
upper = max(actual.max(), predicted.max())

plt.plot(
    [lower, upper],
    [lower, upper],
    linestyle="--",
    label="Perfect prediction"
)

plt.xlabel("Actual Consumption (kW)")
plt.ylabel("Predicted Consumption (kW)")
plt.title("GridSense AI - Actual vs Predicted")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "actual_vs_predicted_scatter.png",
    dpi=300
)

plt.close()

# ==========================================
# PLOT 2: RESIDUAL DISTRIBUTION
# ==========================================

plt.figure(figsize=(9, 6))

plt.hist(
    df["Residual"],
    bins=50,
    edgecolor="black",
    alpha=0.8
)

plt.axvline(
    0,
    linestyle="--",
    label="Zero error"
)

plt.xlabel("Prediction Residual (kW)")
plt.ylabel("Frequency")
plt.title("GridSense AI - Residual Distribution")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "residual_distribution.png",
    dpi=300
)

plt.close()

# ==========================================
# PLOT 3: RESIDUALS OVER TIME
# ==========================================

if "Datetime" in df.columns:

    df["Datetime"] = pd.to_datetime(
        df["Datetime"],
        errors="coerce"
    )

    timed_df = df.dropna(subset=["Datetime"])

    if not timed_df.empty:

        plt.figure(figsize=(12, 5))

        plt.scatter(
            timed_df["Datetime"],
            timed_df["Residual"],
            alpha=0.4
        )

        plt.axhline(
            0,
            linestyle="--"
        )

        plt.xlabel("Date")
        plt.ylabel("Residual (kW)")
        plt.title("GridSense AI - Prediction Errors Over Time")
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / "residuals_over_time.png",
            dpi=300
        )

        plt.close()

# ==========================================
# COMPLETION
# ==========================================

print("\nGenerated evaluation files:")

for filename in [
    "test_metrics.csv",
    "test_predictions_with_residuals.csv",
    "actual_vs_predicted_scatter.png",
    "residual_distribution.png",
    "residuals_over_time.png"
]:

    path = OUTPUT_DIR / filename

    if path.exists():
        print(f"Saved: {filename}")

print("\nSTAGE 9 COMPLETED SUCCESSFULLY!")


from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingRegressor
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --------------------------------------
# 1. PROJECT PATHS
# --------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "electricity_features.csv"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

TARGET = "Global_active_power"

print("\nGRID SENSE AI")
print("ADVANCED MACHINE LEARNING")
print("=" * 55)

# --------------------------------------
# 2. LOAD DATA
# --------------------------------------

if not DATA_PATH.exists():
    raise FileNotFoundError(
        "Feature dataset not found. Run feature_engineering.py first."
    )

df = pd.read_csv(DATA_PATH, parse_dates=["Datetime"])
df = df.set_index("Datetime").sort_index()

if TARGET not in df.columns:
    raise ValueError(f"Missing target column: {TARGET}")

X = df.drop(columns=[TARGET]).select_dtypes(include=[np.number])
y = df[TARGET]

if X.empty:
    raise ValueError("No numeric input features found.")

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("Input features contain missing or infinite values.")

if not np.isfinite(y.to_numpy()).all():
    raise ValueError("Target contains missing or infinite values.")

print("Dataset records:", len(df))
print("Input features:", X.shape[1])

# --------------------------------------
# 3. CHRONOLOGICAL DATA SPLIT
# --------------------------------------

total = len(df)

train_end = int(total * 0.70)
val_end = int(total * 0.85)

X_train = X.iloc[:train_end]
y_train = y.iloc[:train_end]

X_val = X.iloc[train_end:val_end]
y_val = y.iloc[train_end:val_end]

X_test = X.iloc[val_end:]
y_test = y.iloc[val_end:]

print("\nDATA SPLIT")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))

# --------------------------------------
# 4. EVALUATION FUNCTION
# --------------------------------------

def evaluate(actual, predicted):

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }

# --------------------------------------
# 5. SEASONAL NAIVE BASELINE
# --------------------------------------

if "lag_24" not in X.columns:
    raise ValueError("lag_24 feature is required for baseline.")

baseline_val = X_val["lag_24"]
baseline_test = X_test["lag_24"]

results = []

results.append({
    "Model": "Seasonal Naive (24h)",
    **evaluate(y_val, baseline_val)
})

# --------------------------------------
# 6. DEFINE ML MODELS
# --------------------------------------

models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=20,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),

    "HistGradientBoosting": HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.08,
        max_leaf_nodes=31,
        random_state=42
    )
}

# Add XGBoost if installed
try:
    from xgboost import XGBRegressor

    models["XGBoost"] = XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    )

except ImportError:
    print("\nXGBoost is not installed. Skipping XGBoost.")

# --------------------------------------
# 7. TRAIN AND VALIDATE MODELS
# --------------------------------------

trained_models = {}

for name, model in models.items():

    print(f"\nTraining: {name}")

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    metrics = evaluate(y_val, predictions)

    results.append({
        "Model": name,
        **metrics
    })

    trained_models[name] = model

    print("Validation MAE:", round(metrics["MAE"], 5))
    print("Validation RMSE:", round(metrics["RMSE"], 5))
    print("Validation R2:", round(metrics["R2"], 5))

# --------------------------------------
# 8. COMPARE VALIDATION RESULTS
# --------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="RMSE"
).reset_index(drop=True)

print("\nMODEL COMPARISON")
print("=" * 55)
print(results_df.to_string(index=False))

results_df.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False
)

# --------------------------------------
# 9. SELECT BEST ML MODEL
# --------------------------------------

ml_results = results_df[
    results_df["Model"] != "Seasonal Naive (24h)"
]

if ml_results.empty:
    raise RuntimeError("No machine-learning model trained.")

best_name = ml_results.iloc[0]["Model"]

print("\nBest ML model:", best_name)

# --------------------------------------
# 10. RETRAIN ON TRAIN + VALIDATION
# --------------------------------------

best_model = models[best_name]

X_train_val = pd.concat([X_train, X_val])
y_train_val = pd.concat([y_train, y_val])

best_model.fit(X_train_val, y_train_val)

# --------------------------------------
# 11. FINAL TEST EVALUATION
# --------------------------------------

test_predictions = best_model.predict(X_test)

test_metrics = evaluate(y_test, test_predictions)

baseline_test_metrics = evaluate(
    y_test,
    baseline_test
)

print("\nFINAL TEST RESULTS")
print("=" * 55)

for metric, value in test_metrics.items():
    print(f"{metric}: {value:.5f}")

print("\nSEASONAL NAIVE TEST BASELINE")

for metric, value in baseline_test_metrics.items():
    print(f"{metric}: {value:.5f}")

# --------------------------------------
# 12. SAVE MODEL
# --------------------------------------

model_path = MODEL_DIR / "best_electricity_model.pkl"

joblib.dump(best_model, model_path)

# --------------------------------------
# 13. SAVE TEST PREDICTIONS
# --------------------------------------

prediction_df = pd.DataFrame({
    "Actual": y_test,
    "Predicted": test_predictions,
    "Baseline_24h": baseline_test
}, index=y_test.index)

prediction_df.to_csv(
    OUTPUT_DIR / "test_predictions.csv",
    index_label="Datetime"
)

# --------------------------------------
# 14. SAVE TEST METRICS
# --------------------------------------

pd.DataFrame([
    {"Model": best_name, **test_metrics},
    {
        "Model": "Seasonal Naive (24h)",
        **baseline_test_metrics
    }
]).to_csv(
    OUTPUT_DIR / "test_metrics.csv",
    index=False
)

print("\n" + "=" * 55)
print("STAGE 6 COMPLETED SUCCESSFULLY!")
print("Selected model:", best_name)
print("Saved model:", model_path)
print("Saved comparison:", OUTPUT_DIR / "model_comparison.csv")
print("Saved predictions:", OUTPUT_DIR / "test_predictions.csv")
print("=" * 55)

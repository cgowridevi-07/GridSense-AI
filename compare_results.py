
import pandas as pd
import numpy as np

files = [
    "outputs/forecast_test_comparison.csv",
    "outputs/test_predictions_with_residuals.csv"
]

for file in files:
    print("\n" + "=" * 50)
    print("FILE:", file)

    df = pd.read_csv(file)

    print("Records:", len(df))
    print("Date range:", df["Datetime"].min(), "to", df["Datetime"].max())

    actual = df["Actual"]
    predicted = df["Predicted"]

    mae = np.mean(np.abs(actual - predicted))
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))
    r2 = 1 - (
        np.sum((actual - predicted) ** 2)
        / np.sum((actual - actual.mean()) ** 2)
    )

    print("MAE:", round(mae, 6))
    print("RMSE:", round(rmse, 6))
    print("R2:", round(r2, 6))

    print("\nFirst 3 records:")
    print(df.head(3).to_string(index=False))

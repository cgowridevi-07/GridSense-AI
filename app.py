
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# ==========================================================
# GRIDSENSE AI
# Intelligent Electricity Forecasting & Anomaly Detection
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

st.set_page_config(
    page_title="GridSense AI | Energy Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================================
# PROFESSIONAL DARK THEME
# ==========================================================

st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0b1120, #111c32);
}

[data-testid="stSidebar"] {
    background-color: #101b2e;
}

[data-testid="stHeader"] {
    background: transparent;
}

h1, h2, h3, h4 {
    color: #e5efff !important;
}

[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li {
    color: #bdc9dc;
}

[data-testid="stMetric"] {
    background: #17263e;
    border: 1px solid #263b5c;
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    color: #55d6be !important;
}

[data-testid="stMetricLabel"] {
    color: #bdc9dc !important;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #263b5c;
    border-radius: 10px;
}

.stButton button {
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)


# ==========================================================
# FILE PATHS
# ==========================================================

FILES = {
    "historical": DATA_DIR / "electricity_hourly.csv",
    "forecast": OUTPUT_DIR / "7_day_electricity_forecast.csv",
    "anomalies": OUTPUT_DIR / "electricity_anomaly_report.csv",
    "summary": OUTPUT_DIR / "anomaly_summary.csv",
    "comparison": OUTPUT_DIR / "model_comparison.csv",
    "predictions": OUTPUT_DIR / "forecast_test_comparison.csv",
    "metrics": OUTPUT_DIR / "test_metrics.csv",
    "residuals": OUTPUT_DIR / "test_predictions_with_residuals.csv",
    "scatter": OUTPUT_DIR / "actual_vs_predicted_scatter.png",
    "residual_plot": OUTPUT_DIR / "residual_distribution.png",
    "time_residual_plot": OUTPUT_DIR / "residuals_over_time.png"
}


# ==========================================================
# DATA LOADING FUNCTIONS
# ==========================================================

@st.cache_data
def load_csv(path_string):
    path = Path(path_string)

    if not path.exists():
        return None

    return pd.read_csv(path)


def load_image(path):
    if path.exists():
        st.image(str(path), use_container_width=True)
    else:
        st.info(f"Image not generated yet: {path.name}")


def numeric_column(df, column):
    if column in df.columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    return df


def load_data(name):
    return load_csv(str(FILES[name]))


def date_column(df):
    if df is None:
        return None

    possible = ["Datetime", "Date", "Timestamp", "datetime"]

    for col in possible:
        if col in df.columns:
            return col

    return None


def prepare_dates(df):
    if df is None:
        return None

    df = df.copy()
    col = date_column(df)

    if col:
        df[col] = pd.to_datetime(
            df[col],
            errors="coerce"
        )

    return df


# Load datasets
historical = prepare_dates(load_data("historical"))
forecast = prepare_dates(load_data("forecast"))
anomalies = prepare_dates(load_data("anomalies"))
summary = load_data("summary")
comparison = load_data("comparison")
predictions = prepare_dates(load_data("predictions"))
metrics = load_data("metrics")
residuals = prepare_dates(load_data("residuals"))


# ==========================================================
# SIDEBAR NAVIGATION
# ==========================================================

st.sidebar.markdown(
    """
    <h1 style='color:#55d6be;'>⚡ GridSense AI</h1>
    <p>INTELLIGENT ENERGY ANALYTICS</p>
    """,
    unsafe_allow_html=True
)

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Executive Overview",
        "Future Forecasting",
        "Model Intelligence",
        "Anomaly Monitoring",
        "Actual vs Predicted",
        "Data Explorer"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### Project Information")
st.sidebar.write("Machine Learning")
st.sidebar.write("Time Series Forecasting")
st.sidebar.write("Anomaly Detection")
st.sidebar.write("Electricity Analytics")

st.sidebar.divider()

st.sidebar.caption("GridSense AI | Final Year Project | 2026")


# ==========================================================
# EXECUTIVE OVERVIEW
# ==========================================================

if page == "Executive Overview":

    st.title("⚡ GridSense AI")
    st.subheader(
        "Intelligent Electricity Consumption Forecasting "
        "and Anomaly Detection"
    )

    st.caption(
        "A machine learning platform for understanding "
        "electricity usage patterns and predicting future demand."
    )

    if historical is None:
        st.error("Historical dataset not found.")
        st.info("Expected: data/electricity_hourly.csv")
        st.stop()

    target = "Global_active_power"

    if target not in historical.columns:
        st.error(f"Missing column: {target}")
        st.stop()

    historical = numeric_column(historical, target)
    valid = historical.dropna(subset=[target])

    if valid.empty:
        st.error("No valid historical electricity records.")
        st.stop()

    average = valid[target].mean()
    maximum = valid[target].max()
    minimum = valid[target].min()
    records = len(valid)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Average Consumption", f"{average:.3f} kW")
    c2.metric("Peak Consumption", f"{maximum:.3f} kW")
    c3.metric("Minimum Consumption", f"{minimum:.3f} kW")
    c4.metric("Historical Records", f"{records:,}")

    st.divider()

    st.markdown("### Historical Electricity Consumption")

    dt = date_column(valid)

    if dt:
        chart_data = valid.dropna(subset=[dt]).tail(24 * 30)

        fig = px.line(
            chart_data,
            x=dt,
            y=target,
            template="plotly_dark",
            title="Historical Consumption - Last 30 Days"
        )

        fig.update_layout(height=450)

        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Date column not found in historical dataset.")

    left, right = st.columns(2)

    with left:
        if dt:
            hourly = valid.copy()
            hourly["Hour"] = hourly[dt].dt.hour

            hourly_avg = (
                hourly.groupby("Hour")[target]
                .mean()
                .reset_index()
            )

            fig = px.bar(
                hourly_avg,
                x="Hour",
                y=target,
                title="Average Consumption by Hour",
                template="plotly_dark"
            )

            st.plotly_chart(fig, use_container_width=True)

    with right:
        if dt:
            daily = valid.copy()
            daily["Weekday"] = daily[dt].dt.day_name()

            order = [
                "Monday", "Tuesday", "Wednesday",
                "Thursday", "Friday", "Saturday", "Sunday"
            ]

            daily_avg = (
                daily.groupby("Weekday")[target]
                .mean()
                .reindex(order)
                .reset_index()
            )

            fig = px.bar(
                daily_avg,
                x="Weekday",
                y=target,
                title="Average Consumption by Weekday",
                template="plotly_dark"
            )

            st.plotly_chart(fig, use_container_width=True)


# ==========================================================
# FUTURE FORECASTING
# ==========================================================

elif page == "Future Forecasting":

    st.title("🔮 Future Electricity Forecasting")

    if forecast is None:
        st.warning("Forecast file not found.")
        st.info("Expected: outputs/7_day_electricity_forecast.csv")
        st.stop()

    required = ["Forecast_Consumption"]

    if not all(c in forecast.columns for c in required):
        st.error("Forecast CSV does not contain Forecast_Consumption.")
        st.write("Available columns:", list(forecast.columns))
        st.stop()

    forecast = numeric_column(
        forecast,
        "Forecast_Consumption"
    )

    forecast = forecast.dropna(
        subset=["Forecast_Consumption"]
    )

    if forecast.empty:
        st.warning("No valid forecast records.")
        st.stop()

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Average Forecast",
        f"{forecast['Forecast_Consumption'].mean():.3f} kW"
    )

    c2.metric(
        "Peak Forecast",
        f"{forecast['Forecast_Consumption'].max():.3f} kW"
    )

    c3.metric(
        "Forecast Records",
        f"{len(forecast):,}"
    )

    st.divider()

    dt = date_column(forecast)

    if dt:
        fig = px.line(
            forecast,
            x=dt,
            y="Forecast_Consumption",
            markers=True,
            title="7-Day Electricity Consumption Forecast",
            template="plotly_dark"
        )

        fig.update_layout(height=500)

        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Forecast date column is missing.")

    st.markdown("### Forecast Data")

    st.dataframe(
        forecast,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download 7-Day Forecast",
        forecast.to_csv(index=False),
        file_name="gridsense_7_day_forecast.csv",
        mime="text/csv"
    )

    st.caption(
        "Forecast values are model predictions, not guaranteed "
        "future electricity measurements."
    )


# ==========================================================
# MODEL INTELLIGENCE
# ==========================================================

elif page == "Model Intelligence":

    st.title("🧠 Machine Learning Model Intelligence")

    if comparison is not None:

        st.markdown("### Model Comparison")

        comparison = comparison.copy()

        for col in ["MAE", "RMSE", "R2"]:
            if col in comparison.columns:
                comparison[col] = pd.to_numeric(
                    comparison[col],
                    errors="coerce"
                )

        if "RMSE" in comparison.columns:
            valid_models = comparison.dropna(subset=["RMSE"])

            if not valid_models.empty:

                best = valid_models.loc[
                    valid_models["RMSE"].idxmin()
                ]

                st.metric(
                    "Lowest Comparison RMSE",
                    f"{best['RMSE']:.4f}",
                    help=f"Model: {best.get('Model', 'Unknown')}"
                )

        if "Model" in comparison.columns and "RMSE" in comparison.columns:

            fig = px.bar(
                comparison,
                x="Model",
                y="RMSE",
                color="Model",
                title="Model RMSE Comparison",
                template="plotly_dark"
            )

            st.plotly_chart(fig, use_container_width=True)

        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.warning("Model comparison file is missing.")

    # ------------------------------------------
    # STAGE 9 - ADVANCED MODEL EVALUATION
    # ------------------------------------------

    st.divider()

    st.markdown("## Advanced Model Evaluation")

    st.caption(
        "Evaluation results from the held-out test predictions."
    )

    if metrics is not None:

        st.markdown("### Final Test Metrics")

        if {"Metric", "Value"}.issubset(metrics.columns):

            metric_map = dict(
                zip(metrics["Metric"], metrics["Value"])
            )

            a, b, c = st.columns(3)

            if "MAE" in metric_map:
                a.metric("Test MAE", f"{float(metric_map['MAE']):.4f}")

            if "RMSE" in metric_map:
                b.metric("Test RMSE", f"{float(metric_map['RMSE']):.4f}")

            if "R2" in metric_map:
                c.metric("Test R²", f"{float(metric_map['R2']):.4f}")

        st.dataframe(
            metrics,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info("Run Stage 9 to generate test_metrics.csv.")

    st.markdown("### Actual vs Predicted Scatter Plot")
    load_image(FILES["scatter"])

    st.markdown("### Residual Distribution")
    load_image(FILES["residual_plot"])

    st.markdown("### Prediction Errors Over Time")
    load_image(FILES["time_residual_plot"])

    if residuals is not None:

        st.markdown("### Detailed Residual Records")

        st.dataframe(
            residuals.tail(100),
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Residual Analysis",
            residuals.to_csv(index=False),
            file_name="gridsense_residual_analysis.csv",
            mime="text/csv"
        )


# ==========================================================
# ANOMALY MONITORING
# ==========================================================

elif page == "Anomaly Monitoring":

    st.title("🚨 Electricity Anomaly Monitoring")

    if anomalies is None:
        st.warning("Anomaly report not found.")
        st.info("Expected: outputs/electricity_anomaly_report.csv")
        st.stop()

    st.markdown("### Anomaly Summary")

    if summary is not None and not summary.empty:

        summary_row = summary.iloc[0]

        # Use summary fields if available.
        total = summary_row.get("Total Records", None)
        anomaly_count = summary_row.get("Anomalies", None)
        percentage = summary_row.get("Anomaly Percentage", None)

        a, b, c = st.columns(3)

        if pd.notna(total):
            a.metric("Total Records", f"{int(total):,}")

        if pd.notna(anomaly_count):
            b.metric("Detected Anomalies", f"{int(anomaly_count):,}")

        if pd.notna(percentage):
            c.metric("Anomaly Percentage", f"{float(percentage):.2f}%")

    else:
        st.info("Anomaly summary is unavailable.")

    st.divider()

    st.markdown("### Anomaly Records")

    target = "Global_active_power"

    if target in anomalies.columns:

        anomalies = numeric_column(anomalies, target)

        dt = date_column(anomalies)

        if dt:

            fig = px.scatter(
                anomalies.dropna(subset=[dt, target]),
                x=dt,
                y=target,
                title="Unusual Electricity Consumption Records",
                template="plotly_dark",
                color_discrete_sequence=["#ff5252"]
            )

            fig.update_layout(height=450)

            st.plotly_chart(fig, use_container_width=True)

        else:
            st.warning("Datetime column not found in anomaly report.")

    st.dataframe(
        anomalies,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Anomaly Report",
        anomalies.to_csv(index=False),
        file_name="gridsense_anomaly_report.csv",
        mime="text/csv"
    )

    st.caption(
        "Statistical anomalies are flagged records, not automatically "
        "confirmed equipment failures."
    )


# ==========================================================
# ACTUAL VS PREDICTED
# ==========================================================

elif page == "Actual vs Predicted":

    st.title("📈 Actual vs Predicted Consumption")

    if predictions is None:
        st.warning("Prediction comparison file is missing.")
        st.stop()

    required = ["Actual", "Predicted"]

    if not all(c in predictions.columns for c in required):
        st.error("Prediction CSV has unexpected columns.")
        st.write("Available columns:", list(predictions.columns))
        st.stop()

    predictions = numeric_column(predictions, "Actual")
    predictions = numeric_column(predictions, "Predicted")

    predictions = predictions.dropna(
        subset=["Actual", "Predicted"]
    )

    if predictions.empty:
        st.warning("No valid prediction records.")
        st.stop()

    actual = predictions["Actual"]
    predicted = predictions["Predicted"]

    mae = np.mean(np.abs(actual - predicted))
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))

    c1, c2, c3 = st.columns(3)

    c1.metric("Test MAE", f"{mae:.4f}")
    c2.metric("Test RMSE", f"{rmse:.4f}")
    c3.metric("Test Records", f"{len(predictions):,}")

    st.divider()

    dt = date_column(predictions)

    if dt:

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=predictions[dt],
                y=actual,
                mode="lines",
                name="Actual"
            )
        )

        fig.add_trace(
            go.Scatter(
                x=predictions[dt],
                y=predicted,
                mode="lines",
                name="Predicted"
            )
        )

        fig.update_layout(
            title="Actual vs Predicted Electricity Consumption",
            template="plotly_dark",
            height=500,
            xaxis_title="Date",
            yaxis_title="Electricity Consumption (kW)"
        )

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning("Datetime column is unavailable.")

    st.markdown("### Prediction Records")

    st.dataframe(
        predictions.tail(200),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Prediction Results",
        predictions.to_csv(index=False),
        file_name="gridsense_predictions.csv",
        mime="text/csv"
    )


# ==========================================================
# DATA EXPLORER
# ==========================================================

elif page == "Data Explorer":

    st.title("📊 Historical Data Explorer")

    if historical is None:
        st.warning("Historical dataset is missing.")
        st.stop()

    st.markdown("### Dataset Preview")

    st.dataframe(
        historical.head(500),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    a, b, c = st.columns(3)

    a.metric("Total Rows", f"{len(historical):,}")
    b.metric("Total Columns", len(historical.columns))
    c.metric(
        "Missing Values",
        f"{historical.isna().sum().sum():,}"
    )

    st.markdown("### Statistical Summary")

    numeric = historical.select_dtypes(
        include=np.number
    )

    st.dataframe(
        numeric.describe().T,
        use_container_width=True
    )

    st.markdown("### Missing Value Analysis")

    missing = (
        historical.isna()
        .sum()
        .reset_index()
    )

    missing.columns = ["Column", "Missing Values"]

    st.dataframe(
        missing,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Historical Dataset",
        historical.to_csv(index=False),
        file_name="gridsense_historical_data.csv",
        mime="text/csv"
    )


# ==========================================================
# FOOTER
# ==========================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; padding:15px;">
        <h3 style="color:#55d6be;">⚡ GridSense AI</h3>
        <p>Intelligent Electricity Consumption Forecasting</p>
        <p>Machine Learning | Time Series Analysis | Anomaly Detection</p>
        <p>Final Year Project - 2026</p>
    </div>
    """,
    unsafe_allow_html=True
)


# GridSense AI
## Intelligent Electricity Consumption Forecasting and Anomaly Detection Using Machine Learning

### 1. Project Overview
GridSense AI is a machine-learning-based electricity consumption analysis system. It studies historical electricity usage, predicts future consumption and identifies unusual consumption patterns.

### 2. Objectives
- Analyze historical electricity consumption.
- Perform time-series data preprocessing.
- Extract meaningful time-based features.
- Compare multiple machine learning models.
- Forecast future electricity consumption.
- Detect unusual consumption patterns.
- Display results through an interactive dashboard.

### 3. Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Streamlit
- Plotly
- Matplotlib
- Seaborn

### 4. Machine Learning Models
- Linear Regression
- Random Forest
- XGBoost
- HistGradientBoosting
- Seasonal Naive Baseline

### 5. Main Features
- Electricity consumption analysis
- Future consumption forecasting
- Model performance comparison
- Anomaly monitoring
- Actual vs Predicted visualization
- Interactive dashboard

### 6. Project Structure
GridSense_AI/
- app.py
- requirements.txt
- data/
- models/
- outputs/
- src/

### 7. Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 8. Run the Dashboard

```bash
streamlit run app.py
```

### 9. Evaluation
The project evaluates forecasting models using:
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R2)

### 10. Expected Outcome
The system provides an interactive platform for analyzing electricity usage, forecasting future consumption and monitoring unusual consumption patterns.

### 11. Future Enhancements
- Real-time smart meter integration
- Weather-based consumption forecasting
- Advanced deep learning models
- Automated anomaly alerts
- Cloud deployment

### 12. Dataset
The project uses the UCI Individual Household Electric Power Consumption dataset.

Dataset source:
https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

import pandas as pd
import numpy as np
import sklearn
import xgboost
import streamlit
import plotly
import statsmodels

print("=" * 45)
print("       GRIDSENSE AI - ENVIRONMENT CHECK")
print("=" * 45)

print("Pandas:", pd.__version__)
print("NumPy:", np.__version__)
print("Scikit-learn:", sklearn.__version__)
print("XGBoost:", xgboost.__version__)
print("Streamlit:", streamlit.__version__)
print("Plotly:", plotly.__version__)
print("Statsmodels:", statsmodels.__version__)

print("\nAll libraries imported successfully!")
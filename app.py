import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)

from statsmodels.tsa.arima.model import ARIMA

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="Sales Forecasting System",
    layout="wide"
)

# -----------------------------------
# TITLE
# -----------------------------------

st.title("Sales Forecasting System")

st.write(
    "Machine Learning and Time Series Forecasting using Walmart Dataset"
)

# -----------------------------------
# LOAD DATASETS
# -----------------------------------

try:

    train_df = pd.read_csv("train.csv")

    features_df = pd.read_csv("features.csv")

except:

    st.error(
        "train.csv or features.csv file not found"
    )

    st.stop()

# -----------------------------------
# MERGE DATASETS
# -----------------------------------

df = pd.merge(
    train_df,
    features_df,
    on=['Store', 'Date', 'IsHoliday']
)

# -----------------------------------
# DATA PREPROCESSING
# -----------------------------------

df['Date'] = pd.to_datetime(df['Date'])

df = df.sort_values('Date')

# Fill missing values

df.fillna(0, inplace=True)

# Create date features

df['Day'] = df['Date'].dt.day

df['Month'] = df['Date'].dt.month

df['Year'] = df['Date'].dt.year

# -----------------------------------
# SHOW DATASET
# -----------------------------------

st.subheader("Dataset Preview")

st.dataframe(df.head())

# -----------------------------------
# SALES TREND GRAPH
# -----------------------------------

st.subheader("Sales Trend Over Time")

fig1, ax1 = plt.subplots(figsize=(12,5))

ax1.plot(
    df['Date'][:500],
    df['Weekly_Sales'][:500]
)

ax1.set_xlabel("Date")

ax1.set_ylabel("Weekly Sales")

ax1.set_title("Weekly Sales Trend")

st.pyplot(fig1)

# -----------------------------------
# HOLIDAY SALES ANALYSIS
# -----------------------------------

st.subheader("Holiday Sales Analysis")

holiday_sales = df.groupby(
    'IsHoliday'
)['Weekly_Sales'].mean()

fig2, ax2 = plt.subplots()

holiday_sales.plot(
    kind='bar',
    ax=ax2
)

ax2.set_xlabel("Holiday")

ax2.set_ylabel("Average Weekly Sales")

st.pyplot(fig2)

# -----------------------------------
# LOAD TRAINED MODEL
# -----------------------------------

try:

    with open(
        'model.pkl',
        'rb'
    ) as file:

        model = pickle.load(file)

except:

    st.error(
        "model.pkl file not found"
    )

    st.stop()

# -----------------------------------
# FEATURES AND TARGET
# -----------------------------------

X = df[[
    'IsHoliday',
    'Temperature',
    'Fuel_Price',
    'CPI',
    'Unemployment',
    'Day',
    'Month',
    'Year'
]]

y = df['Weekly_Sales']

# -----------------------------------
# PREDICTIONS
# -----------------------------------

predictions = model.predict(X)

# -----------------------------------
# MODEL EVALUATION
# -----------------------------------

mae = mean_absolute_error(
    y,
    predictions
)

mse = mean_squared_error(
    y,
    predictions
)

rmse = np.sqrt(mse)

st.subheader("Model Evaluation")

col1, col2, col3 = st.columns(3)

col1.metric(
    "MAE",
    f"{mae:.2f}"
)

col2.metric(
    "MSE",
    f"{mse:.2f}"
)

col3.metric(
    "RMSE",
    f"{rmse:.2f}"
)

# -----------------------------------
# ACTUAL VS PREDICTED GRAPH
# -----------------------------------

st.subheader("Actual vs Predicted Sales")

fig3, ax3 = plt.subplots(figsize=(12,5))

ax3.plot(
    y.values[:100],
    label='Actual Sales'
)

ax3.plot(
    predictions[:100],
    label='Predicted Sales'
)

ax3.legend()

st.pyplot(fig3)

# -----------------------------------
# ARIMA FORECASTING
# -----------------------------------

st.subheader(
    "ARIMA Time Series Forecasting"
)

sales_series = df['Weekly_Sales']

# Use smaller sample for faster execution

sales_series_small = sales_series[:1000]

arima_model = ARIMA(
    sales_series_small,
    order=(2,1,2)
)

arima_model_fit = arima_model.fit()

forecast = arima_model_fit.forecast(
    steps=10
)

st.write("Next 10 Weeks Forecast")

st.write(forecast)

# Forecast graph

fig4, ax4 = plt.subplots(figsize=(12,5))

ax4.plot(
    sales_series_small.values,
    label='Historical Sales'
)

ax4.plot(
    range(
        len(sales_series_small),
        len(sales_series_small)+10
    ),
    forecast,
    label='Forecast Sales'
)

ax4.legend()

st.pyplot(fig4)

# -----------------------------------
# USER INPUT PREDICTION
# -----------------------------------

st.subheader("Predict Future Sales")

holiday = st.selectbox(
    "Holiday Week?",
    [0,1]
)

temperature = st.number_input(
    "Temperature",
    value=25.0
)

fuel_price = st.number_input(
    "Fuel Price",
    value=3.0
)

cpi = st.number_input(
    "CPI",
    value=200.0
)

unemployment = st.number_input(
    "Unemployment Rate",
    value=8.0
)

day = st.number_input(
    "Day",
    min_value=1,
    max_value=31,
    value=1
)

month = st.number_input(
    "Month",
    min_value=1,
    max_value=12,
    value=1
)

year = st.number_input(
    "Year",
    min_value=2024,
    max_value=2035,
    value=2025
)

# -----------------------------------
# CREATE INPUT DATAFRAME
# -----------------------------------

future_data = pd.DataFrame({

    'IsHoliday':[holiday],

    'Temperature':[temperature],

    'Fuel_Price':[fuel_price],

    'CPI':[cpi],

    'Unemployment':[unemployment],

    'Day':[day],

    'Month':[month],

    'Year':[year]
})

# -----------------------------------
# PREDICT FUTURE SALES
# -----------------------------------

future_prediction = model.predict(
    future_data
)

st.success(f"Predicted Weekly Sales: ${future_prediction[0]:,.2f}")

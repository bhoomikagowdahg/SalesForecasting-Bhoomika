# Sales Forecasting System using Machine Learning and Time Series Analysis

## Project Overview

The Sales Forecasting System is a Machine Learning and Time Series Analysis based project developed to predict future sales using historical sales data.

This system helps businesses:
- Analyze sales trends
- Identify seasonal patterns
- Predict future demand
- Improve inventory planning
- Make data-driven business decisions

The project uses the Walmart Sales Forecasting Dataset and provides an interactive Streamlit dashboard for visualization and prediction.

---

# Objectives

The main objectives of this project are:

- Predict future sales using historical sales data
- Improve inventory and resource management
- Identify seasonal trends and sales patterns
- Reduce overstock and stockout problems
- Automate sales forecasting using machine learning

---

# Problem Statement

Traditional sales forecasting methods are often:
- Time consuming
- Less accurate
- Difficult to scale for large datasets

Businesses face challenges such as:
- Incorrect inventory management
- Revenue loss
- Poor demand prediction

This project solves these problems using Machine Learning and Time Series Forecasting techniques.

---

# Dataset Description

## Dataset Used
Walmart Sales Forecasting Dataset from Kaggle

Dataset Link:
https://www.kaggle.com/competitions/walmart-recruiting-store-sales-forecasting/data

---

## Files Used

### 1. train.csv
Contains:
- Store information
- Weekly sales data
- Date
- Holiday information

### 2. features.csv
Contains:
- Temperature
- Fuel price
- CPI
- Unemployment
- Holiday information

---

# Features Used in the Project

| Feature Name | Description |
|---|---|
| Store | Store identifier |
| Date | Sales date |
| Weekly_Sales | Weekly sales amount |
| IsHoliday | Holiday indicator |
| Temperature | Store temperature |
| Fuel_Price | Fuel price |
| CPI | Consumer Price Index |
| Unemployment | Unemployment rate |

---

# Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| VS Code | IDE |
| Pandas | Data Processing |
| NumPy | Numerical Computation |
| Matplotlib | Data Visualization |
| Scikit-learn | Machine Learning |
| Statsmodels | ARIMA Forecasting |
| Streamlit | Web Application |
| Pickle | Model Saving |

---

# Project Workflow

## Step 1 — Data Collection
- Download Walmart dataset from Kaggle
- Load train.csv and features.csv

---

## Step 2 — Data Preprocessing
- Merge datasets
- Handle missing values
- Convert Date column to datetime
- Extract Day, Month, Year

---

## Step 3 — Exploratory Data Analysis (EDA)
Visualizations performed:
- Sales trends over time
- Holiday sales comparison
- Actual vs predicted sales
- Forecasting graph

---

## Step 4 — Machine Learning Model
Machine Learning algorithm used:

### Random Forest Regressor

Reason for selecting:
- High accuracy
- Handles large datasets
- Works well for regression problems

---

## Step 5 — Time Series Forecasting

### ARIMA Model

Used for:
- Forecasting future sales
- Time series trend analysis

---

## Step 6 — Model Evaluation

Evaluation metrics used:

| Metric | Description |
|---|---|
| MAE | Mean Absolute Error |
| MSE | Mean Squared Error |
| RMSE | Root Mean Squared Error |

---

# Streamlit Dashboard Features

The Streamlit application provides:

- Dataset preview
- Sales trend visualization
- Holiday sales analysis
- Actual vs predicted sales graph
- Future sales forecasting
- Interactive prediction form
- ARIMA forecasting graph

---

# System Architecture

The project flow follows:

1. Data Collection
2. Data Preprocessing
3. Feature Engineering
4. Model Training
5. Time Series Forecasting
6. Prediction Generation
7. Visualization
8. User Interaction through Streamlit

---

# Expected Output

The project generates:
- Future weekly sales prediction
- Forecast graphs
- Seasonal sales trends
- Business insights
- Interactive forecasting dashboard

---

# Advantages

- Improves sales prediction accuracy
- Helps businesses plan inventory
- Reduces losses due to poor forecasting
- Provides automated forecasting
- Easy-to-use dashboard interface

---

# Limitations

- Requires historical data
- Prediction accuracy depends on data quality
- Sudden market changes may affect forecasts

---

# Future Enhancements

Possible future improvements:
- Real-time forecasting
- Deep learning models (LSTM)
- Cloud deployment
- Multi-store forecasting
- Product-wise forecasting

---

# Project Structure

```text
SalesForecastingProject/
│
├── app.py
├── train_model.py
├── train.csv
├── features.csv
├── model.pkl
├── requirements.txt
└── README.md
```

---

# Installation and Setup

## Step 1 — Clone Repository

```bash
git clone https://github.com/yourusername/SalesForecastingProject.git
```

---

## Step 2 — Open Project Folder

```bash
cd SalesForecastingProject
```

---

## Step 3 — Install Required Libraries

```bash
pip install -r requirements.txt
```

---

## Step 4 — Train Machine Learning Model

```bash
python train_model.py
```

This creates:
- model.pkl

---

## Step 5 — Run Streamlit Application

```bash
streamlit run app.py
```

---

# Sample Output

The application displays:
- Forecast graphs
- Sales analysis
- Predicted future sales
- Evaluation metrics
- Interactive dashboard

---

# Conclusion

The Sales Forecasting System successfully predicts future sales using Machine Learning and Time Series Analysis techniques.

The project demonstrates:
- Data preprocessing
- Forecasting models
- Visualization
- Interactive dashboard development

This system can help businesses make better strategic and inventory management decisions.

---

# Author

## Bhoomika Gowda H G

Data Science Project

---

# GitHub Repository

(Add your GitHub repository link here)

---

# Acknowledgement

Dataset Source:
Walmart Sales Forecasting Dataset — Kaggle

Tools and Libraries:
- Python
- Streamlit
- Scikit-learn
- Statsmodels
- Pandas
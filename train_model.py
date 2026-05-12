import pandas as pd
import pickle

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# LOAD DATASETS

train_df = pd.read_csv("train.csv")

features_df = pd.read_csv("features.csv")

# MERGE DATASETS

df = pd.merge(
    train_df,
    features_df,
    on=['Store', 'Date', 'IsHoliday']
)

# DATE PROCESSING

df['Date'] = pd.to_datetime(df['Date'])

df['Day'] = df['Date'].dt.day
df['Month'] = df['Date'].dt.month
df['Year'] = df['Date'].dt.year

# HANDLE MISSING VALUES

df.fillna(0, inplace=True)

# FEATURES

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

# TARGET

y = df['Weekly_Sales']

# TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# MODEL

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# PREDICTIONS

predictions = model.predict(X_test)

# EVALUATION

mae = mean_absolute_error(y_test, predictions)

print("Model Trained Successfully")

print(f"MAE: {mae}")

# SAVE MODEL

with open('model.pkl', 'wb') as file:
    pickle.dump(model, file)

print("model.pkl created successfully")
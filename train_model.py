import pandas as pd

df = pd.read_csv("C:/Users/asus/Desktop/crop_yield_project/data/crop_production.csv")

print("First 5 rows of the dataset:")
print(df.head())

print("\nDataset Shape (rows, columns):")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nDataset Info:")
print(df.info())

print("\nMissing values in each column:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())

df = df.drop(columns=["District_Name", "Crop_Year"])

# STEP 4: Data Cleaning & Feature Engineering

print("ACTUAL COLUMNS IN DATASET:")
print(df.columns)

# Drop unnecessary columns safely
columns_to_drop = ["District_Name", "Crop_Year"]
df = df.drop(columns=[col for col in columns_to_drop if col in df.columns])

# Remove missing values
df = df.dropna()

# Remove invalid area values
df = df[df["Area"] > 0]

# Create Yield feature
df["Yield"] = df["Production"] / df["Area"]

# Drop Production column
df = df.drop(columns=["Production"])

# Select final columns
df = df[["State_Name", "Crop", "Season", "Area", "Yield"]]

print("\nCleaned Dataset Preview:")
print(df.head())

print("\nCleaned Dataset Info:")
print(df.info())

print("\nDataset before encoding:")
print(df.head())

df_encoded = pd.get_dummies(
    df,
    columns=["State_Name", "Crop", "Season"]
)

print("\nDataset after encoding:")
print(df_encoded.head())

X = df_encoded.drop("Yield", axis=1)
y = df_encoded["Yield"]

print("\nFeature matrix shape:", X.shape)
print("Target vector shape:", y.shape)

print(df.columns)


from sklearn.model_selection import train_test_split


X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("\nTraining set shape:")
print(X_train.shape, y_train.shape)

print("\nTesting set shape:")
print(X_test.shape, y_test.shape)

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)

print("Linear Regression and Random Forest models trained successfully")


from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Predictions
lr_predictions = lr_model.predict(X_test)
rf_predictions = rf_model.predict(X_test)

# Linear Regression Evaluation
lr_mae = mean_absolute_error(y_test, lr_predictions)
lr_rmse = np.sqrt(mean_squared_error(y_test, lr_predictions))
lr_r2 = r2_score(y_test, lr_predictions)

print("\nLinear Regression Performance:")
print("MAE:", lr_mae)
print("RMSE:", lr_rmse)
print("R2 Score:", lr_r2)

# Random Forest Evaluation
rf_mae = mean_absolute_error(y_test, rf_predictions)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_predictions))
rf_r2 = r2_score(y_test, rf_predictions)

print("\nRandom Forest Performance:")
print("MAE:", rf_mae)
print("RMSE:", rf_rmse)
print("R2 Score:", rf_r2)

# Model Comparison
if rf_r2 > lr_r2:
    print("\nRandom Forest selected as final model.")
else:
    print("\nLinear Regression selected as final model.")

import joblib

joblib.dump(rf_model, "model/crop_yield_model.pkl")

print("\nModel saved successfully as crop_yield_model.pkl")

joblib.dump(X.columns.tolist(), "model/feature_columns.pkl")


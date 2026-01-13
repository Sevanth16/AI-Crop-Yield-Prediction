import joblib
import pandas as pd

model = joblib.load("model/crop_yield_model.pkl")

# Load feature columns
feature_columns = joblib.load("model/feature_columns.pkl")

print("Model and feature columns loaded successfully")

sample_input = {
    "State_Name": "Karnataka",
    "Crop": "Rice",
    "Season": "Kharif",
    "Area": 2.0
}

input_df = pd.DataFrame([sample_input])

input_encoded = pd.get_dummies(input_df)

# Align input with training features
input_encoded = input_encoded.reindex(
    columns=feature_columns,
    fill_value=0
)

prediction = model.predict(input_encoded)

print("\nPredicted Crop Yield:")
print(prediction[0], "tons per hectare")
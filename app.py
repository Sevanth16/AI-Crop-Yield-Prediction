from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained model and feature columns
model = joblib.load("model/crop_yield_model.pkl")
feature_columns = joblib.load("model/feature_columns.pkl")

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        state = request.form["state"]
        crop = request.form["crop"]
        season = request.form["season"]
        area = float(request.form["area"])

        # Create input dataframe
        input_data = pd.DataFrame([{
            "State_Name": state,
            "Crop": crop,
            "Season": season,
            "Area": area
        }])

        # One-hot encode input
        input_encoded = pd.get_dummies(input_data)

        # Align with training features
        input_encoded = input_encoded.reindex(
            columns=feature_columns,
            fill_value=0
        )

        # Predict
        prediction = model.predict(input_encoded)[0]

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)


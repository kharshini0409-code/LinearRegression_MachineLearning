from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load trained objects
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    # Collect input from form
    input_data = {
        "Area": float(request.form["Area"]),
        "Bedrooms": int(request.form["Bedrooms"]),
        "Bathrooms": int(request.form["Bathrooms"]),
        "Floors": int(request.form["Floors"]),
        "YearBuilt": int(request.form["YearBuilt"]),
        "Garage": int(request.form["Garage"]),
        "Location": request.form["Location"],
        "Condition": request.form["Condition"]
    }

    # Convert to DataFrame
    input_df = pd.DataFrame([input_data])

    # One-hot encode categorical values
    input_df = pd.get_dummies(input_df)

    # Align columns with training data
    input_df = input_df.reindex(columns=columns, fill_value=0)

    # Scale input (IMPORTANT: transform only)
    input_scaled = scaler.transform(input_df)

    # Predict
    predicted_price = model.predict(input_scaled)[0]

    # 🔐 Business rule to avoid negative / unrealistic prices
    MIN_PRICE = 100000  # ₹1 Lakh minimum realistic value
    predicted_price = max(predicted_price, MIN_PRICE)

    return render_template(
        "index.html",
        prediction_text=f"Estimated House Price: ₹ {predicted_price:,.2f}"
    )

if __name__ == "__main__":
    app.run(debug=True)

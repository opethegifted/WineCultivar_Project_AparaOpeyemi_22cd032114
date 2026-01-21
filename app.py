from flask import Flask, render_template, request
import os
import joblib
import numpy as np

app = Flask(__name__)

# Try to load model and scaler
model_path = 'model/wine_cultivar_model.pkl'
scaler_path = 'model/scaler.pkl'

try:
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    model_loaded = True
except Exception as e:
    print("Warning: Could not load model/scaler. GUI will not make predictions.")
    print("Error details:", e)
    model_loaded = False

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model_loaded:
        return "Model not loaded. Cannot make predictions."

    try:
        # Get input from form
        features = ['alcohol', 'malic_acid', 'ash', 'alcalinity_of_ash', 'magnesium', 'total_phenols']
        input_values = [float(request.form[f]) for f in features]

        # Scale input
        input_scaled = scaler.transform([input_values])

        # Predict
        prediction = model.predict(input_scaled)[0]
        return f"Predicted Wine Cultivar: Cultivar {prediction + 1}"  # +1 to match 1,2,3 labeling
    except Exception as e:
        return f"Error in prediction: {e}"

if __name__ == "__main__":
    app.run(debug=True)

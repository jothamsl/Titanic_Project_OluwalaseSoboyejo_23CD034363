"""
Titanic Survival Prediction - Flask Web Application
Student: Oluwalase Soboyejo
Matric Number: 23CD034363

This Flask application provides a web interface for predicting
Titanic passenger survival using a trained Random Forest model.
"""

from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

# Get the directory of this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'model')

# Load the trained model and preprocessors
try:
    model = joblib.load(os.path.join(MODEL_DIR, 'titanic_survival_model.pkl'))
    scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
    encoders = joblib.load(os.path.join(MODEL_DIR, 'encoders.pkl'))
    feature_info = joblib.load(os.path.join(MODEL_DIR, 'feature_info.pkl'))
    print("Model and preprocessors loaded successfully!")
except FileNotFoundError as e:
    print(f"Error loading model files: {e}")
    print("Please run model_building.py first to generate the model files.")
    model = None
    scaler = None
    encoders = None
    feature_info = None


@app.route('/')
def home():
    """Render the home page with the prediction form."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests from the form."""
    if model is None:
        return render_template('index.html',
                               prediction_text='Error: Model not loaded. Please train the model first.',
                               error=True)

    try:
        # Get form data
        pclass = int(request.form['pclass'])
        sex = request.form['sex']
        age = float(request.form['age'])
        fare = float(request.form['fare'])
        embarked = request.form['embarked']

        # Validate inputs
        if age < 0 or age > 120:
            raise ValueError("Age must be between 0 and 120")
        if fare < 0:
            raise ValueError("Fare cannot be negative")
        if pclass not in [1, 2, 3]:
            raise ValueError("Passenger class must be 1, 2, or 3")

        # Encode categorical variables
        sex_encoded = encoders['sex'].transform([sex])[0]
        embarked_encoded = encoders['embarked'].transform([embarked])[0]

        # Create feature array
        features = np.array([[pclass, sex_encoded, age, fare, embarked_encoded]])

        # Scale features
        features_scaled = scaler.transform(features)

        # Make prediction
        prediction = model.predict(features_scaled)[0]
        prediction_proba = model.predict_proba(features_scaled)[0]

        # Format result
        if prediction == 1:
            result = "Survived"
            probability = prediction_proba[1] * 100
            result_class = "survived"
        else:
            result = "Did Not Survive"
            probability = prediction_proba[0] * 100
            result_class = "not-survived"

        return render_template('index.html',
                               prediction_text=result,
                               probability=f"{probability:.1f}%",
                               result_class=result_class,
                               # Pass back the form values to maintain state
                               pclass=pclass,
                               sex=sex,
                               age=age,
                               fare=fare,
                               embarked=embarked)

    except ValueError as e:
        return render_template('index.html',
                               prediction_text=f'Error: {str(e)}',
                               error=True)
    except Exception as e:
        return render_template('index.html',
                               prediction_text=f'Error: An unexpected error occurred - {str(e)}',
                               error=True)


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for JSON-based predictions."""
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500

    try:
        data = request.get_json()

        pclass = int(data['pclass'])
        sex = data['sex']
        age = float(data['age'])
        fare = float(data['fare'])
        embarked = data['embarked']

        # Encode categorical variables
        sex_encoded = encoders['sex'].transform([sex])[0]
        embarked_encoded = encoders['embarked'].transform([embarked])[0]

        # Create feature array
        features = np.array([[pclass, sex_encoded, age, fare, embarked_encoded]])

        # Scale features
        features_scaled = scaler.transform(features)

        # Make prediction
        prediction = model.predict(features_scaled)[0]
        prediction_proba = model.predict_proba(features_scaled)[0]

        return jsonify({
            'survived': bool(prediction),
            'prediction': 'Survived' if prediction == 1 else 'Did Not Survive',
            'probability_survived': float(prediction_proba[1]),
            'probability_not_survived': float(prediction_proba[0])
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/health')
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None
    })


if __name__ == '__main__':
    # Run the Flask application
    # For development: debug=True
    # For production: debug=False
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)

# 🚢 Titanic Survival Prediction System

**Student:** Oluwalase Soboyejo  
**Matric Number:** 23CD034363  
**Course:** CSC334 - Python II

## Project Overview

A machine learning web application that predicts whether a passenger would have survived the Titanic disaster based on their characteristics. The system uses a Random Forest Classifier trained on the famous Titanic dataset.

## Features

- **Machine Learning Model:** Random Forest Classifier with ~79% accuracy
- **Web Interface:** User-friendly Flask-based GUI
- **Real-time Predictions:** Instant survival probability calculations
- **Responsive Design:** Works on desktop and mobile devices

## Input Features (5 Selected)

| Feature | Description |
|---------|-------------|
| **Pclass** | Passenger Class (1st, 2nd, or 3rd) |
| **Sex** | Gender (male or female) |
| **Age** | Age in years |
| **Fare** | Ticket price paid |
| **Embarked** | Port of Embarkation (C=Cherbourg, Q=Queenstown, S=Southampton) |

## Project Structure

```
/Titanic_Project_OluwalaseSoboyejo_23CD034363/
├── app.py                          # Flask web application
├── requirements.txt                # Python dependencies
├── Procfile                        # Deployment configuration
├── runtime.txt                     # Python version specification
├── Titanic_hosted_webGUI_link.txt  # Deployment information
├── README.md                       # This file
├── /model/
│   ├── model_building.py           # Model training script
│   ├── model_building.ipynb        # Jupyter notebook version
│   ├── titanic_survival_model.pkl  # Trained model
│   ├── scaler.pkl                  # StandardScaler
│   ├── encoders.pkl                # Label encoders
│   └── feature_info.pkl            # Feature information
├── /static/
│   └── style.css                   # Stylesheet
└── /templates/
    └── index.html                  # Web interface template
```

## Installation

### Prerequisites
- Python 3.10+ installed
- pip package manager

### Steps

1. **Clone the repository:**
   ```bash
   git clone https://github.com/jothamsl/Titanic_Project_OluwalaseSoboyejo_23CD034363.git
   cd Titanic_Project_OluwalaseSoboyejo_23CD034363
   ```

2. **Create a virtual environment (optional but recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Train the model (if pkl files don't exist):**
   ```bash
   cd model
   python model_building.py
   cd ..
   ```

5. **Run the application:**
   ```bash
   python app.py
   ```

6. **Access the web interface:**
   Open your browser and navigate to `http://localhost:5000`

## Usage

1. Open the web application in your browser
2. Fill in the passenger details:
   - Select Passenger Class (1st, 2nd, or 3rd)
   - Select Sex (Male or Female)
   - Enter Age in years
   - Enter Fare amount
   - Select Port of Embarkation
3. Click "Predict Survival"
4. View the prediction result and confidence level

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Home page with prediction form |
| `/predict` | POST | Form-based prediction |
| `/api/predict` | POST | JSON API for predictions |
| `/health` | GET | Health check endpoint |

### API Example

```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"pclass": 1, "sex": "female", "age": 29, "fare": 100, "embarked": "C"}'
```

## Model Information

- **Algorithm:** Random Forest Classifier
- **Model Persistence:** Joblib
- **Accuracy:** ~79%
- **Training Data:** Titanic: Machine Learning from Disaster dataset

### Data Preprocessing

1. **Missing Values:**
   - Age: Filled with median
   - Embarked: Filled with mode
   - Fare: Filled with median

2. **Encoding:**
   - Sex: Label Encoded (female=0, male=1)
   - Embarked: Label Encoded (C=0, Q=1, S=2)

3. **Scaling:**
   - StandardScaler applied to all features

## Deployment

### Render.com

1. Connect your GitHub repository to Render
2. Create a new Web Service
3. Set build command: `pip install -r requirements.txt`
4. Set start command: `gunicorn app:app`

### PythonAnywhere

1. Upload project files
2. Create a web app with Flask
3. Configure WSGI file to point to app.py

## Technologies Used

- **Backend:** Flask, Python 3.12
- **ML Library:** scikit-learn
- **Data Processing:** pandas, numpy
- **Model Persistence:** joblib
- **Frontend:** HTML5, CSS3
- **Deployment:** Gunicorn

## License

This project is created for educational purposes as part of CSC334 - Python II coursework.

## Acknowledgments

- Dataset: [Titanic: Machine Learning from Disaster](https://www.kaggle.com/c/titanic)
- Course: CSC334 - Python II

---

**Submission Deadline:** Friday, February 5, 2026, 11:59 PM
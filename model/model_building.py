"""
Titanic Survival Prediction - Model Development
Student: Oluwalase Soboyejo
Matric Number: 23CD034363

This script performs the following:
1. Loads the Titanic dataset
2. Performs data preprocessing (handling missing values, encoding, scaling)
3. Implements Random Forest Classifier
4. Trains and evaluates the model
5. Saves the trained model and preprocessor
6. Demonstrates model reload and prediction
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib
import os

# =============================================================================
# 1. Load the Titanic Dataset
# =============================================================================
print("=" * 60)
print("TITANIC SURVIVAL PREDICTION - MODEL DEVELOPMENT")
print("=" * 60)
print("\n1. Loading the Titanic Dataset...")

# Load dataset from URL (Titanic dataset from seaborn/GitHub)
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

print(f"   Dataset loaded successfully!")
print(f"   Shape: {df.shape}")
print(f"\n   First 5 rows:")
print(df.head())

print(f"\n   Dataset columns: {df.columns.tolist()}")
print(f"\n   Dataset info:")
print(df.info())

# =============================================================================
# 2. Data Preprocessing
# =============================================================================
print("\n" + "=" * 60)
print("2. Data Preprocessing")
print("=" * 60)

# 2a. Feature Selection - Select 5 features from the allowed list
# Selected features: Pclass, Sex, Age, Fare, Embarked
# These are commonly the most predictive features for survival
selected_features = ['Pclass', 'Sex', 'Age', 'Fare', 'Embarked']
target = 'Survived'

print(f"\n   Selected Features (5): {selected_features}")
print(f"   Target Variable: {target}")

# Create a working copy with selected features and target
df_working = df[selected_features + [target]].copy()

print(f"\n   Working dataset shape: {df_working.shape}")

# 2b. Handling Missing Values
print("\n   2a. Handling Missing Values...")
print(f"   Missing values before handling:")
print(df_working.isnull().sum())

# Fill Age with median (common approach for age)
df_working['Age'].fillna(df_working['Age'].median(), inplace=True)

# Fill Embarked with mode (most frequent value)
df_working['Embarked'].fillna(df_working['Embarked'].mode()[0], inplace=True)

# Fill Fare with median (in case of missing values)
df_working['Fare'].fillna(df_working['Fare'].median(), inplace=True)

print(f"\n   Missing values after handling:")
print(df_working.isnull().sum())

# 2c. Encoding Categorical Variables
print("\n   2b. Encoding Categorical Variables...")

# Encode 'Sex' column (male=1, female=0)
label_encoder_sex = LabelEncoder()
df_working['Sex_encoded'] = label_encoder_sex.fit_transform(df_working['Sex'])
print(f"   Sex encoding: {dict(zip(label_encoder_sex.classes_, label_encoder_sex.transform(label_encoder_sex.classes_)))}")

# Encode 'Embarked' column (C=0, Q=1, S=2)
label_encoder_embarked = LabelEncoder()
df_working['Embarked_encoded'] = label_encoder_embarked.fit_transform(df_working['Embarked'])
print(f"   Embarked encoding: {dict(zip(label_encoder_embarked.classes_, label_encoder_embarked.transform(label_encoder_embarked.classes_)))}")

# 2d. Prepare features for modeling
feature_columns = ['Pclass', 'Sex_encoded', 'Age', 'Fare', 'Embarked_encoded']
X = df_working[feature_columns]
y = df_working[target]

print(f"\n   Final feature columns: {feature_columns}")
print(f"   X shape: {X.shape}")
print(f"   y shape: {y.shape}")

# 2e. Feature Scaling
print("\n   2c. Feature Scaling...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=feature_columns)

print(f"   Scaling applied using StandardScaler")
print(f"   Scaled data statistics:")
print(X_scaled.describe())

# =============================================================================
# 3. Split Data into Training and Testing Sets
# =============================================================================
print("\n" + "=" * 60)
print("3. Splitting Data into Training and Testing Sets")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f"   Training set size: {X_train.shape[0]}")
print(f"   Testing set size: {X_test.shape[0]}")
print(f"   Training set survival distribution:\n{y_train.value_counts()}")
print(f"   Testing set survival distribution:\n{y_test.value_counts()}")

# =============================================================================
# 4. Implement and Train Random Forest Classifier
# =============================================================================
print("\n" + "=" * 60)
print("4. Training Random Forest Classifier")
print("=" * 60)

# Initialize Random Forest Classifier with optimized parameters
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

print("\n   Model: Random Forest Classifier")
print("   Parameters:")
print(f"   - n_estimators: 100")
print(f"   - max_depth: 10")
print(f"   - min_samples_split: 5")
print(f"   - min_samples_leaf: 2")
print(f"   - random_state: 42")

# Train the model
print("\n   Training the model...")
model.fit(X_train, y_train)
print("   Model trained successfully!")

# =============================================================================
# 5. Model Evaluation
# =============================================================================
print("\n" + "=" * 60)
print("5. Model Evaluation")
print("=" * 60)

# Make predictions on test set
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\n   Accuracy Score: {accuracy:.4f} ({accuracy*100:.2f}%)")

# Confusion Matrix
print("\n   Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(f"   {cm}")

# Classification Report
print("\n   Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Did Not Survive (0)', 'Survived (1)']))

# Feature Importance
print("\n   Feature Importance:")
feature_importance = pd.DataFrame({
    'Feature': feature_columns,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)
print(feature_importance.to_string(index=False))

# =============================================================================
# 6. Save the Trained Model and Preprocessors
# =============================================================================
print("\n" + "=" * 60)
print("6. Saving the Trained Model and Preprocessors")
print("=" * 60)

# Get the directory of this script
script_dir = os.path.dirname(os.path.abspath(__file__))

# Save the model
model_path = os.path.join(script_dir, 'titanic_survival_model.pkl')
joblib.dump(model, model_path)
print(f"   Model saved to: {model_path}")

# Save the scaler
scaler_path = os.path.join(script_dir, 'scaler.pkl')
joblib.dump(scaler, scaler_path)
print(f"   Scaler saved to: {scaler_path}")

# Save the label encoders
encoders = {
    'sex': label_encoder_sex,
    'embarked': label_encoder_embarked
}
encoders_path = os.path.join(script_dir, 'encoders.pkl')
joblib.dump(encoders, encoders_path)
print(f"   Encoders saved to: {encoders_path}")

# Save feature columns for reference
feature_info = {
    'feature_columns': feature_columns,
    'selected_features': selected_features,
    'age_median': df_working['Age'].median(),
    'fare_median': df_working['Fare'].median(),
    'embarked_mode': df_working['Embarked'].mode()[0]
}
feature_info_path = os.path.join(script_dir, 'feature_info.pkl')
joblib.dump(feature_info, feature_info_path)
print(f"   Feature info saved to: {feature_info_path}")

print("\n   All artifacts saved using Joblib!")

# =============================================================================
# 7. Demonstrate Model Reload and Prediction
# =============================================================================
print("\n" + "=" * 60)
print("7. Demonstrating Model Reload and Prediction")
print("=" * 60)

# Load the saved model
print("\n   Loading saved model...")
loaded_model = joblib.load(model_path)
loaded_scaler = joblib.load(scaler_path)
loaded_encoders = joblib.load(encoders_path)
loaded_feature_info = joblib.load(feature_info_path)
print("   Model and preprocessors loaded successfully!")

# Create a sample passenger for prediction
print("\n   Sample Passenger Data:")
sample_passenger = {
    'Pclass': 1,           # First class
    'Sex': 'female',       # Female passenger
    'Age': 29,             # 29 years old
    'Fare': 100.0,         # Fare paid
    'Embarked': 'C'        # Embarked at Cherbourg
}
print(f"   {sample_passenger}")

# Preprocess the sample data
sex_encoded = loaded_encoders['sex'].transform([sample_passenger['Sex']])[0]
embarked_encoded = loaded_encoders['embarked'].transform([sample_passenger['Embarked']])[0]

sample_features = np.array([[
    sample_passenger['Pclass'],
    sex_encoded,
    sample_passenger['Age'],
    sample_passenger['Fare'],
    embarked_encoded
]])

# Scale the features
sample_scaled = loaded_scaler.transform(sample_features)

# Make prediction
prediction = loaded_model.predict(sample_scaled)[0]
prediction_proba = loaded_model.predict_proba(sample_scaled)[0]

print(f"\n   Prediction Result:")
print(f"   - Survived: {'Yes' if prediction == 1 else 'No'}")
print(f"   - Probability of Not Surviving: {prediction_proba[0]:.2%}")
print(f"   - Probability of Surviving: {prediction_proba[1]:.2%}")

# Test with another sample (male, third class)
print("\n   Another Sample Passenger (for comparison):")
sample_passenger_2 = {
    'Pclass': 3,           # Third class
    'Sex': 'male',         # Male passenger
    'Age': 35,             # 35 years old
    'Fare': 7.25,          # Lower fare
    'Embarked': 'S'        # Embarked at Southampton
}
print(f"   {sample_passenger_2}")

sex_encoded_2 = loaded_encoders['sex'].transform([sample_passenger_2['Sex']])[0]
embarked_encoded_2 = loaded_encoders['embarked'].transform([sample_passenger_2['Embarked']])[0]

sample_features_2 = np.array([[
    sample_passenger_2['Pclass'],
    sex_encoded_2,
    sample_passenger_2['Age'],
    sample_passenger_2['Fare'],
    embarked_encoded_2
]])

sample_scaled_2 = loaded_scaler.transform(sample_features_2)
prediction_2 = loaded_model.predict(sample_scaled_2)[0]
prediction_proba_2 = loaded_model.predict_proba(sample_scaled_2)[0]

print(f"\n   Prediction Result:")
print(f"   - Survived: {'Yes' if prediction_2 == 1 else 'No'}")
print(f"   - Probability of Not Surviving: {prediction_proba_2[0]:.2%}")
print(f"   - Probability of Surviving: {prediction_proba_2[1]:.2%}")

# =============================================================================
# Summary
# =============================================================================
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"""
   Student: Oluwalase Soboyejo
   Matric Number: 23CD034363

   Machine Learning Algorithm: Random Forest Classifier
   Model Persistence Method: Joblib

   Features Used (5):
   - Pclass (Passenger Class)
   - Sex (Gender)
   - Age (Age in years)
   - Fare (Ticket fare)
   - Embarked (Port of Embarkation)

   Model Performance:
   - Accuracy: {accuracy:.2%}

   Files Saved:
   - titanic_survival_model.pkl (trained model)
   - scaler.pkl (StandardScaler)
   - encoders.pkl (Label Encoders)
   - feature_info.pkl (Feature information)
""")
print("=" * 60)
print("Model development completed successfully!")
print("=" * 60)

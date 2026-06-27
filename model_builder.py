import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

def train_model(X_train, X_test, y_train, y_test, model_type="Random Forest"):
    """
    Train a diabetes prediction model.
    
    Args:
        X_train: Training features.
        X_test: Testing features.
        y_train: Training target.
        y_test: Testing target.
        model_type (str): Type of model to train.
        
    Returns:
        tuple: Trained model, accuracy, classification report, and confusion matrix.
    """
    # Create the appropriate model
    if model_type == "Random Forest":
        model = RandomForestClassifier(
            n_estimators=100, 
            max_depth=10, 
            random_state=42
        )
    elif model_type == "Logistic Regression":
        model = LogisticRegression(
            max_iter=1000, 
            random_state=42,
            C=1.0
        )
    else:  # Support Vector Machine
        model = SVC(
            probability=True, 
            kernel='rbf', 
            random_state=42,
            C=1.0
        )
    
    # Train the model
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    class_report = classification_report(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)
    
    return model, accuracy, class_report, conf_matrix

def predict_diabetes_risk(train_df, user_df):
    """
    Predict diabetes risk for user input data.
    
    Args:
        train_df (pd.DataFrame): Training data.
        user_df (pd.DataFrame): User input data.
        
    Returns:
        tuple: Risk probability and risk category.
    """
    try:
        # Prepare the data - ensure we have both Yes and No in the target variable
        if train_df['Diabetes_Status'].nunique() < 2:
            # If only one class exists in the data, return a default prediction
            return 0.5, "Moderate Risk"
        
        # Process features
        X = train_df.drop('Diabetes_Status', axis=1)
        y = train_df['Diabetes_Status'].map({'Yes': 1, 'No': 0})
        
        # Align user data with training data columns
        missing_cols = set(X.columns) - set(user_df.columns)
        for col in missing_cols:
            user_df[col] = X[col].median()  # Use median for missing columns
        
        # Ensure same column order
        user_df = user_df[X.columns]
        
        # Train a simpler model with fewer estimators to reduce memory usage
        model = RandomForestClassifier(n_estimators=50, max_depth=8, random_state=42, n_jobs=-1)
        model.fit(X, y)
        
        # Make prediction
        risk_probability = model.predict_proba(user_df)[0][1]
        
        # Define risk categories
        if risk_probability < 0.25:
            risk_category = "Low Risk"
        elif risk_probability < 0.5:
            risk_category = "Moderate Risk"
        else:
            risk_category = "High Risk"
        
        return risk_probability, risk_category
    
    except Exception as e:
        print(f"Error in prediction: {e}")
        # Return default values in case of errors
        return 0.5, "Moderate Risk (Error in prediction)"

def prepare_user_input(user_input, train_df):
    """
    Prepare user input for prediction.
    
    Args:
        user_input (dict): User provided data.
        train_df (pd.DataFrame): Training data for reference.
        
    Returns:
        pd.DataFrame: Processed user input.
    """
    # Convert to DataFrame
    user_df = pd.DataFrame([user_input])
    
    # Process categorical variables the same way as the training data
    categorical_cols = train_df.select_dtypes(include=['object']).columns
    categorical_cols = [col for col in categorical_cols if col != 'Diabetes_Status']
    
    # Handle binary variables
    binary_cols = ['Family_History', 'Hypertension', 'Health_Insurance', 
                  'Regular_Checkups', 'Medication_For_Chronic_Conditions']
    
    for col in binary_cols:
        if col in user_df.columns:
            user_df[col] = user_df[col].map({'Yes': 1, 'No': 0})
    
    # Handle ordinal variables
    if 'Physical_Activity' in user_df.columns:
        user_df['Physical_Activity'] = user_df['Physical_Activity'].map({'Low': 0, 'Medium': 1, 'High': 2})
    
    if 'Stress_Level' in user_df.columns:
        user_df['Stress_Level'] = user_df['Stress_Level'].map({'Low': 0, 'Medium': 1, 'High': 2})
    
    if 'Alcohol_Intake' in user_df.columns:
        user_df['Alcohol_Intake'] = user_df['Alcohol_Intake'].map({'None': 0, 'Moderate': 1, 'High': 2})
    
    if 'Smoking_Status' in user_df.columns:
        user_df['Smoking_Status'] = user_df['Smoking_Status'].map({'Never': 0, 'Former': 1, 'Current': 2})
    
    # Handle other categorical variables
    if 'Gender' in user_df.columns:
        user_df['Gender'] = user_df['Gender'].map({'Male': 0, 'Female': 1, 'Other': 2})
    
    if 'Diet_Type' in user_df.columns:
        user_df['Diet_Type'] = user_df['Diet_Type'].map({'Vegetarian': 0, 'Non-Vegetarian': 1, 'Vegan': 2})
    
    if 'Urban_Rural' in user_df.columns:
        user_df['Urban_Rural'] = user_df['Urban_Rural'].map({'Rural': 0, 'Urban': 1})
    
    # Ensure user_df has the same columns as train_df (excluding target)
    train_cols = train_df.drop('Diabetes_Status', axis=1).columns
    for col in train_cols:
        if col not in user_df.columns:
            # If column is missing, add it with median value from training data
            user_df[col] = train_df[col].median()
    
    # Ensure the same column order
    user_df = user_df[train_cols]
    
    return user_df

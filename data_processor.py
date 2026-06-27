import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

def load_and_preprocess_data(file_path):
    """
    Load and preprocess the diabetes dataset.
    
    Args:
        file_path (str): Path to the dataset.
        
    Returns:
        pd.DataFrame: Preprocessed dataframe.
    """
    try:
        # Load data with explicit encoding
        df = pd.read_csv(file_path, encoding='utf-8')
        
        # Limit the dataset size to prevent memory issues
        max_rows = 2000
        if len(df) > max_rows:
            df = df.sample(max_rows, random_state=42)
        
        # Check for missing values and handle them
        if df.isnull().sum().sum() > 0:
            # Fill numeric columns with median
            numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
            for col in numeric_cols:
                df[col].fillna(df[col].median(), inplace=True)
            
            # Fill categorical columns with mode
            categorical_cols = df.select_dtypes(include=['object']).columns
            for col in categorical_cols:
                df[col].fillna(df[col].mode()[0], inplace=True)
    except Exception as e:
        print(f"Error loading data: {e}")
        raise e
    
    # Handle categorical variables
    # Convert Yes/No columns to 1/0
    binary_cols = ['Family_History', 'Hypertension', 'Polycystic_Ovary_Syndrome', 
                  'Thyroid_Condition', 'Health_Insurance', 'Regular_Checkups', 
                  'Medication_For_Chronic_Conditions']
    
    for col in binary_cols:
        if col in df.columns:
            df[col] = df[col].map({'Yes': 1, 'No': 0})
    
    # Convert ordinal categories
    if 'Physical_Activity' in df.columns:
        df['Physical_Activity'] = df['Physical_Activity'].map({'Low': 0, 'Medium': 1, 'High': 2})
    
    if 'Stress_Level' in df.columns:
        df['Stress_Level'] = df['Stress_Level'].map({'Low': 0, 'Medium': 1, 'High': 2})
    
    if 'Alcohol_Intake' in df.columns:
        df['Alcohol_Intake'] = df['Alcohol_Intake'].map({'None': 0, 'Moderate': 1, 'High': 2})
    
    if 'Smoking_Status' in df.columns:
        df['Smoking_Status'] = df['Smoking_Status'].map({'Never': 0, 'Former': 1, 'Current': 2})
    
    # Handle remaining categorical variables
    categorical_cols = df.select_dtypes(include=['object']).columns
    categorical_cols = [col for col in categorical_cols if col not in ['Diabetes_Status']]
    
    for col in categorical_cols:
        if col == 'Gender':
            df[col] = df[col].map({'Male': 0, 'Female': 1, 'Other': 2})
        elif col == 'Diet_Type':
            df[col] = df[col].map({'Vegetarian': 0, 'Non-Vegetarian': 1, 'Vegan': 2})
        elif col == 'Urban_Rural':
            df[col] = df[col].map({'Rural': 0, 'Urban': 1})
    
    return df

def get_data_summary(df):
    """
    Generate a statistical summary of the dataset.
    
    Args:
        df (pd.DataFrame): The dataframe to summarize.
        
    Returns:
        pd.DataFrame: Summary statistics.
    """
    # Select only numeric columns for summary
    numeric_df = df.select_dtypes(include=['float64', 'int64'])
    
    # Create a summary dataframe
    summary = numeric_df.describe().T
    
    # Add additional statistics
    summary['median'] = numeric_df.median()
    summary['mode'] = numeric_df.mode().iloc[0]
    summary['missing'] = numeric_df.isnull().sum()
    summary['missing_percent'] = (numeric_df.isnull().sum() / len(df)) * 100
    
    # Round values for better presentation
    summary = summary.round(2)
    
    return summary

def encode_categorical_features(df):
    """
    Encode categorical features for model training.
    
    Args:
        df (pd.DataFrame): The dataframe with categorical features.
        
    Returns:
        pd.DataFrame: Dataframe with encoded features.
    """
    df_encoded = df.copy()
    
    # Identify categorical columns (excluding target)
    categorical_cols = df.select_dtypes(include=['object']).columns
    categorical_cols = [col for col in categorical_cols if col != 'Diabetes_Status']
    
    # Encode each categorical column
    le = LabelEncoder()
    for col in categorical_cols:
        df_encoded[col] = le.fit_transform(df[col])
    
    return df_encoded

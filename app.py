import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from data_processor import load_and_preprocess_data, get_data_summary
from visualizer import (
    plot_correlation_heatmap, 
    plot_distribution, 
    plot_feature_importance,
    plot_scatter_relationship
)
from model_builder import train_model, predict_diabetes_risk

# Page configuration
st.set_page_config(
    page_title="Diabetes Risk Analysis & Prediction",
    page_icon="🩺",
    layout="wide"
)

# App title and description
st.title("Diabetes Risk Analysis & Prediction Dashboard")
st.markdown("""
    This application allows you to explore diabetes data and predict diabetes risk based on health metrics.
    Upload your own dataset or use the sample data provided.
""")

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select a page",
    ["Data Overview", "Data Exploration", "Correlation Analysis", "Prediction Model"]
)

# Load and preprocess data
@st.cache_data(ttl=3600)
def get_data():
    try:
        # Default to using the provided dataset
        file_path = "data/diabetes_prediction_india.csv"
        df = load_and_preprocess_data(file_path)
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        # Return an empty DataFrame with expected columns if data loading fails
        return pd.DataFrame()

# Get the data
df = get_data()

# Check if the DataFrame is empty and display error
if df.empty:
    st.error("Unable to load the diabetes dataset. Please check the file path and format.")
    st.stop()

# DATA OVERVIEW PAGE
if page == "Data Overview":
    st.header("Data Overview")
    
    # Display data summary
    st.subheader("Dataset Information")
    st.write(f"Number of records: {df.shape[0]}")
    st.write(f"Number of features: {df.shape[1]}")
    
    # Display first few rows of the dataset
    st.subheader("Sample Data")
    st.dataframe(df.head(10))
    
    # Display column information
    st.subheader("Column Information")
    column_info = pd.DataFrame({
        'Column': df.columns,
        'Data Type': df.dtypes,
        'Missing Values': df.isnull().sum(),
        'Unique Values': [df[col].nunique() for col in df.columns]
    })
    st.dataframe(column_info)
    
    # Basic statistics of the data
    st.subheader("Statistical Summary")
    st.write(get_data_summary(df))
    
    # Distribution of target variable
    st.subheader("Diabetes Status Distribution")
    fig = px.pie(
        df, 
        names='Diabetes_Status', 
        title='Distribution of Diabetes Status',
        color_discrete_sequence=px.colors.qualitative.Set3
    )
    st.plotly_chart(fig)

# DATA EXPLORATION PAGE
elif page == "Data Exploration":
    st.header("Data Exploration")
    
    # Feature selection
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Explore Feature Distributions")
        feature = st.selectbox(
            "Select a feature to visualize its distribution:",
            options=[col for col in df.columns if col not in ['Diabetes_Status']]
        )
        
        # Group by diabetes status
        group_by = st.checkbox("Group by Diabetes Status")
        
        plot_type = st.radio(
            "Select plot type:",
            ["Histogram", "Box Plot", "Violin Plot"]
        )
    
    with col2:
        if plot_type == "Histogram":
            fig = plot_distribution(df, feature, group_by, plot_type="histogram")
        elif plot_type == "Box Plot":
            fig = plot_distribution(df, feature, group_by, plot_type="box")
        else:
            fig = plot_distribution(df, feature, group_by, plot_type="violin")
        
        st.plotly_chart(fig)
    
    # Scatter plot for relationship between two variables
    st.subheader("Explore Relationship Between Features")
    col1, col2 = st.columns(2)
    
    with col1:
        x_feature = st.selectbox(
            "Select X-axis feature:",
            options=[col for col in df.columns if col not in ['Diabetes_Status']]
        )
        
        y_feature = st.selectbox(
            "Select Y-axis feature:",
            options=[col for col in df.columns if col not in ['Diabetes_Status', x_feature]]
        )
        
        color_by = st.checkbox("Color by Diabetes Status", value=True)
    
    with col2:
        fig = plot_scatter_relationship(df, x_feature, y_feature, color_by)
        st.plotly_chart(fig)
    
    # Demographic analysis
    st.subheader("Demographic Analysis")
    col1, col2 = st.columns(2)
    
    with col1:
        demographic_feature = st.selectbox(
            "Select a demographic feature:",
            options=['Age', 'Gender', 'BMI', 'Urban_Rural']
        )
    
    with col2:
        if demographic_feature in ['Gender', 'Urban_Rural']:
            # Bar chart for categorical features
            fig = px.bar(
                df.groupby([demographic_feature, 'Diabetes_Status']).size().reset_index(name='Count'),
                x=demographic_feature,
                y='Count',
                color='Diabetes_Status',
                barmode='group',
                title=f'Diabetes Status by {demographic_feature}'
            )
        else:
            # Box plot for numerical features
            fig = px.box(
                df,
                x='Diabetes_Status',
                y=demographic_feature,
                color='Diabetes_Status',
                title=f'{demographic_feature} Distribution by Diabetes Status'
            )
        
        st.plotly_chart(fig)

# CORRELATION ANALYSIS PAGE
elif page == "Correlation Analysis":
    st.header("Correlation Analysis")
    
    st.subheader("Feature Correlation Heatmap")
    
    # Feature selection for correlation analysis
    selected_features = st.multiselect(
        "Select features for correlation analysis:",
        options=[col for col in df.columns if col != 'Diabetes_Status'],
        default=['Age', 'BMI', 'Fasting_Blood_Sugar', 'HBA1C', 'Cholesterol_Level']
    )
    
    if len(selected_features) > 1:
        fig = plot_correlation_heatmap(df, selected_features)
        st.pyplot(fig)
    else:
        st.warning("Please select at least two features for correlation analysis.")
    
    # Pairplot for multiple feature relationships
    st.subheader("Pairwise Relationships")
    
    # Limit selection to prevent performance issues
    pairplot_features = st.multiselect(
        "Select features for pairwise plots (recommend 2-4 features):",
        options=[col for col in df.columns if col != 'Diabetes_Status'],
        default=['Age', 'BMI', 'Fasting_Blood_Sugar']
    )
    
    if 2 <= len(pairplot_features) <= 5:  # Limit to 5 features for performance
        fig = px.scatter_matrix(
            df,
            dimensions=pairplot_features,
            color='Diabetes_Status',
            opacity=0.7,
            title="Pairwise Relationships between Selected Features"
        )
        st.plotly_chart(fig)
    elif len(pairplot_features) > 5:
        st.warning("Please select no more than 5 features for better performance.")
    else:
        st.warning("Please select at least 2 features for pairwise analysis.")

# PREDICTION MODEL PAGE
elif page == "Prediction Model":
    st.header("Diabetes Risk Prediction")
    
    # Tabs for different functions
    tab1, tab2 = st.tabs(["Train Model", "Make Prediction"])
    
    with tab1:
        st.subheader("Train a Diabetes Prediction Model")
        
        # Model configuration
        st.write("Configure your model:")
        
        col1, col2 = st.columns(2)
        
        with col1:
            model_type = st.selectbox(
                "Select model type:",
                ["Random Forest", "Logistic Regression", "Support Vector Machine"]
            )
            
            test_size = st.slider(
                "Test set size (%):",
                min_value=10,
                max_value=40,
                value=20,
                step=5
            ) / 100
            
        with col2:
            # Feature selection
            selected_model_features = st.multiselect(
                "Select features for the model:",
                options=[col for col in df.columns if col not in ['Diabetes_Status']],
                default=['Age', 'BMI', 'Fasting_Blood_Sugar', 'HBA1C', 'Cholesterol_Level', 
                         'Family_History', 'Physical_Activity', 'Stress_Level']
            )
        
        if st.button("Train Model"):
            if len(selected_model_features) < 2:
                st.error("Please select at least two features for the model.")
            else:
                # Train the model and display results
                with st.spinner("Training model..."):
                    X = df[selected_model_features]
                    y = df['Diabetes_Status'].map({'Yes': 1, 'No': 0})
                    
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=test_size, random_state=42
                    )
                    
                    model, accuracy, classification_report, confusion_matrix_data = train_model(
                        X_train, X_test, y_train, y_test, model_type
                    )
                    
                    # Display results
                    st.success(f"Model trained successfully with accuracy: {accuracy:.2f}")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.subheader("Classification Report")
                        st.text(classification_report)
                        
                        # Feature importance
                        if model_type != "Support Vector Machine":
                            st.subheader("Feature Importance")
                            fig = plot_feature_importance(model, selected_model_features)
                            st.pyplot(fig)
                    
                    with col2:
                        st.subheader("Confusion Matrix")
                        fig, ax = plt.subplots(figsize=(6, 6))
                        sns.heatmap(
                            confusion_matrix_data, 
                            annot=True, 
                            fmt='d', 
                            cmap='Blues',
                            xticklabels=['No Diabetes', 'Diabetes'],
                            yticklabels=['No Diabetes', 'Diabetes'],
                            ax=ax
                        )
                        plt.xlabel('Predicted')
                        plt.ylabel('Actual')
                        st.pyplot(fig)
    
    with tab2:
        st.subheader("Predict Diabetes Risk")
        st.write("Enter patient information below to predict diabetes risk:")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            age = st.number_input("Age", min_value=18, max_value=100, value=45)
            gender = st.selectbox("Gender", options=["Male", "Female", "Other"])
            bmi = st.number_input("BMI", min_value=15.0, max_value=50.0, value=25.0, step=0.1)
            family_history = st.selectbox("Family History of Diabetes", options=["Yes", "No"])
            physical_activity = st.selectbox("Physical Activity Level", options=["Low", "Medium", "High"])
        
        with col2:
            fasting_blood_sugar = st.number_input("Fasting Blood Sugar (mg/dL)", min_value=70.0, max_value=200.0, value=100.0, step=0.1)
            hba1c = st.number_input("HbA1c (%)", min_value=4.0, max_value=15.0, value=5.7, step=0.1)
            cholesterol = st.number_input("Cholesterol Level (mg/dL)", min_value=100.0, max_value=300.0, value=180.0, step=0.1)
            hypertension = st.selectbox("Hypertension", options=["Yes", "No"])
            stress_level = st.selectbox("Stress Level", options=["Low", "Medium", "High"])
        
        with col3:
            diet_type = st.selectbox("Diet Type", options=["Vegetarian", "Non-Vegetarian", "Vegan"])
            smoking = st.selectbox("Smoking Status", options=["Never", "Former", "Current"])
            alcohol = st.selectbox("Alcohol Intake", options=["None", "Moderate", "High"])
            waist_hip_ratio = st.number_input("Waist-Hip Ratio", min_value=0.5, max_value=1.5, value=0.9, step=0.01)
            heart_rate = st.number_input("Heart Rate (bpm)", min_value=50, max_value=120, value=75)
        
        # Create a dictionary with user inputs
        user_data = {
            'Age': age,
            'Gender': gender,
            'BMI': bmi,
            'Family_History': family_history,
            'Physical_Activity': physical_activity,
            'Diet_Type': diet_type,
            'Smoking_Status': smoking,
            'Alcohol_Intake': alcohol,
            'Stress_Level': stress_level,
            'Hypertension': hypertension,
            'Cholesterol_Level': cholesterol,
            'Fasting_Blood_Sugar': fasting_blood_sugar,
            'HBA1C': hba1c,
            'Heart_Rate': heart_rate,
            'Waist_Hip_Ratio': waist_hip_ratio
        }
        
        if st.button("Predict Risk"):
            # Convert to DataFrame
            user_df = pd.DataFrame([user_data])
            
            # Get prediction
            risk_probability, risk_category = predict_diabetes_risk(df, user_df)
            
            # Display prediction results
            st.subheader("Prediction Results")
            
            # Create gauge chart for risk probability
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=risk_probability * 100,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Diabetes Risk"},
                gauge={
                    'axis': {'range': [None, 100]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 25], 'color': "lightgreen"},
                        {'range': [25, 50], 'color': "yellow"},
                        {'range': [50, 75], 'color': "orange"},
                        {'range': [75, 100], 'color': "red"},
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': risk_probability * 100
                    }
                }
            ))
            
            fig.update_layout(height=300)
            
            st.plotly_chart(fig)
            
            if risk_category == "High Risk":
                st.error(f"Result: {risk_category} ({risk_probability:.1%} probability of diabetes)")
                st.write("It is recommended to consult with a healthcare provider for further assessment.")
            elif risk_category == "Moderate Risk":
                st.warning(f"Result: {risk_category} ({risk_probability:.1%} probability of diabetes)")
                st.write("Consider lifestyle changes and regular check-ups to monitor your health.")
            else:
                st.success(f"Result: {risk_category} ({risk_probability:.1%} probability of diabetes)")
                st.write("Continue maintaining a healthy lifestyle and regular check-ups.")
            
            # Add a disclaimer
            st.info(
                "Disclaimer: This prediction is based on a statistical model and should not be "
                "considered as medical advice. Always consult with healthcare professionals for "
                "proper diagnosis and treatment."
            )

# Add footer
st.markdown("---")
st.markdown("Diabetes Risk Analysis & Prediction Dashboard | Created with Streamlit")

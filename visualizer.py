import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import numpy as np
import pandas as pd

def plot_correlation_heatmap(df, selected_features):
    """
    Create a correlation heatmap for selected features.
    
    Args:
        df (pd.DataFrame): The dataframe.
        selected_features (list): List of features to include in the heatmap.
        
    Returns:
        matplotlib.figure.Figure: The correlation heatmap figure.
    """
    try:
        # Create correlation matrix - limit to max 10 features to prevent performance issues
        if len(selected_features) > 10:
            selected_features = selected_features[:10]
            
        corr_matrix = df[selected_features].corr()
        
        # Create heatmap
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        fig = plt.figure(figsize=(10, 8))
        sns.heatmap(
            corr_matrix, 
            mask=mask, 
            annot=True, 
            cmap='coolwarm', 
            fmt=".2f", 
            linewidths=0.5, 
            vmin=-1, 
            vmax=1
        )
        plt.title('Feature Correlation Heatmap', fontsize=16)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        return fig
    except Exception as e:
        print(f"Error creating correlation heatmap: {e}")
        # Return a simple figure with error message
        fig = plt.figure(figsize=(8, 6))
        plt.text(0.5, 0.5, f"Error creating correlation heatmap: {e}", 
                 ha='center', va='center', fontsize=12)
        plt.axis('off')
        return fig

def plot_distribution(df, feature, group_by=False, plot_type="histogram"):
    """
    Plot the distribution of a feature.
    
    Args:
        df (pd.DataFrame): The dataframe.
        feature (str): The feature to plot.
        group_by (bool): Whether to group by diabetes status.
        plot_type (str): Type of plot ('histogram', 'box', or 'violin').
        
    Returns:
        plotly.graph_objects.Figure: The distribution plot.
    """
    if plot_type == "histogram":
        if group_by:
            fig = px.histogram(
                df, 
                x=feature, 
                color='Diabetes_Status',
                marginal='box',
                opacity=0.7,
                barmode='overlay',
                histnorm='probability density',
                title=f'Distribution of {feature} by Diabetes Status'
            )
        else:
            fig = px.histogram(
                df, 
                x=feature,
                marginal='box',
                opacity=0.7,
                histnorm='probability density',
                title=f'Distribution of {feature}'
            )
    
    elif plot_type == "box":
        if group_by:
            fig = px.box(
                df, 
                x='Diabetes_Status', 
                y=feature,
                color='Diabetes_Status',
                title=f'Box Plot of {feature} by Diabetes Status'
            )
        else:
            fig = px.box(
                df, 
                y=feature,
                title=f'Box Plot of {feature}'
            )
    
    else:  # Violin plot
        if group_by:
            fig = px.violin(
                df, 
                x='Diabetes_Status', 
                y=feature,
                color='Diabetes_Status',
                box=True,
                points='all',
                title=f'Violin Plot of {feature} by Diabetes Status'
            )
        else:
            fig = px.violin(
                df, 
                y=feature,
                box=True,
                points='all',
                title=f'Violin Plot of {feature}'
            )
    
    fig.update_layout(height=500)
    return fig

def plot_scatter_relationship(df, x_feature, y_feature, color_by=True):
    """
    Create a scatter plot showing the relationship between two features.
    
    Args:
        df (pd.DataFrame): The dataframe.
        x_feature (str): The feature for x-axis.
        y_feature (str): The feature for y-axis.
        color_by (bool): Whether to color by diabetes status.
        
    Returns:
        plotly.graph_objects.Figure: The scatter plot.
    """
    if color_by:
        fig = px.scatter(
            df, 
            x=x_feature, 
            y=y_feature,
            color='Diabetes_Status',
            opacity=0.7,
            marginal_x='histogram',
            marginal_y='histogram',
            trendline='ols',
            title=f'Relationship between {x_feature} and {y_feature}'
        )
    else:
        fig = px.scatter(
            df, 
            x=x_feature, 
            y=y_feature,
            opacity=0.7,
            marginal_x='histogram',
            marginal_y='histogram',
            trendline='ols',
            title=f'Relationship between {x_feature} and {y_feature}'
        )
    
    fig.update_layout(height=500)
    return fig

def plot_feature_importance(model, feature_names):
    """
    Plot feature importance for a trained model.
    
    Args:
        model: The trained model (must have feature_importances_ attribute).
        feature_names (list): List of feature names.
        
    Returns:
        matplotlib.figure.Figure: The feature importance plot.
    """
    # Get feature importances
    importances = model.feature_importances_
    
    # Sort importances
    indices = np.argsort(importances)[::-1]
    
    # Rearrange feature names based on importance
    sorted_feature_names = [feature_names[i] for i in indices]
    sorted_importances = importances[indices]
    
    # Create plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Create bars
    ax.barh(range(len(sorted_importances)), sorted_importances, align='center')
    
    # Set labels and title
    ax.set_yticks(range(len(sorted_importances)))
    ax.set_yticklabels(sorted_feature_names)
    ax.set_xlabel('Feature Importance')
    ax.set_title('Feature Importance for Diabetes Prediction')
    
    plt.tight_layout()
    return fig

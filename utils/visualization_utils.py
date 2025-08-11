import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA


def create_hist_plot(df, column):
    """
    Create a histogram for a numeric column using Plotly.
    
    Args:
        df: Pandas DataFrame
        column: Column name to plot
    
    Returns:
        Plotly figure
    """
    fig = px.histogram(
        df, 
        x=column,
        title=f'Distribution of {column}',
        marginal='box',
        template='plotly_white',
        color_discrete_sequence=['#3366CC']
    )
    
    fig.update_layout(
        xaxis_title=column,
        yaxis_title='Frequency',
        autosize=True,
        height=400,
    )
    
    return fig


def create_boxplot(df, column):
    """
    Create a boxplot for a numeric column using Plotly.
    
    Args:
        df: Pandas DataFrame
        column: Column name to plot
    
    Returns:
        Plotly figure
    """
    fig = px.box(
        df, 
        y=column,
        title=f'Boxplot of {column}',
        template='plotly_white',
        color_discrete_sequence=['#3366CC']
    )
    
    fig.update_layout(
        yaxis_title=column,
        autosize=True,
        height=400,
    )
    
    return fig


def create_countplot(df, column):
    """
    Create a count plot for a categorical column using Plotly.
    
    Args:
        df: Pandas DataFrame
        column: Column name to plot
    
    Returns:
        Plotly figure
    """
    value_counts = df[column].value_counts().reset_index()
    value_counts.columns = [column, 'count']
    
    fig = px.bar(
        value_counts,
        x=column,
        y='count',
        title=f'Count of {column}',
        template='plotly_white',
        color_discrete_sequence=['#3366CC']
    )
    
    fig.update_layout(
        xaxis_title=column,
        yaxis_title='Count',
        autosize=True,
        height=400,
    )
    
    return fig


def create_scatter_plot(df, x_col, y_col, color_col=None):
    """
    Create a scatter plot for two numeric columns using Plotly.
    
    Args:
        df: Pandas DataFrame
        x_col: Column name for x-axis
        y_col: Column name for y-axis
        color_col: Optional column name for coloring points
    
    Returns:
        Plotly figure
    """
    if color_col:
        fig = px.scatter(
            df,
            x=x_col,
            y=y_col,
            color=color_col,
            title=f'{y_col} vs {x_col} (colored by {color_col})',
            template='plotly_white',
            opacity=0.7,
        )
    else:
        fig = px.scatter(
            df,
            x=x_col,
            y=y_col,
            title=f'{y_col} vs {x_col}',
            template='plotly_white',
            opacity=0.7,
            color_discrete_sequence=['#3366CC']
        )
    
    fig.update_layout(
        xaxis_title=x_col,
        yaxis_title=y_col,
        autosize=True,
        height=500,
    )
    
    return fig


def create_correlation_heatmap(df, columns=None):
    """
    Create a correlation heatmap for numeric columns using Plotly.
    
    Args:
        df: Pandas DataFrame
        columns: List of columns to include (defaults to all numeric columns)
    
    Returns:
        Plotly figure
    """
    if columns is None:
        columns = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    corr = df[columns].corr()
    
    fig = px.imshow(
        corr,
        text_auto='.2f',
        title='Correlation Matrix',
        color_continuous_scale='RdBu_r',
        zmin=-1,
        zmax=1,
    )
    
    fig.update_layout(
        autosize=True,
        height=600,
    )
    
    return fig


def create_pca_plot(df, target_col=None, n_components=2):
    """
    Create a PCA plot from numeric features.
    
    Args:
        df: Pandas DataFrame
        target_col: Target column for coloring points
        n_components: Number of PCA components
    
    Returns:
        Plotly figure
    """
    # Select numeric columns
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    # Remove target column from features if it's included
    if target_col in numeric_cols:
        numeric_cols.remove(target_col)
    
    if len(numeric_cols) < 2:
        return None
    
    # Standardize features
    X = df[numeric_cols].copy()
    for col in X.columns:
        X[col] = (X[col] - X[col].mean()) / X[col].std()
    
    # Perform PCA
    pca = PCA(n_components=min(n_components, len(numeric_cols)))
    components = pca.fit_transform(X)
    
    # Create a DataFrame with PCA results
    pca_df = pd.DataFrame(
        data=components, 
        columns=[f'PC{i+1}' for i in range(components.shape[1])]
    )
    
    # Add target column if specified
    if target_col and target_col in df.columns:
        pca_df[target_col] = df[target_col].values
        
        fig = px.scatter(
            pca_df, 
            x='PC1', 
            y='PC2', 
            color=target_col,
            title=f'PCA Visualization (colored by {target_col})',
            template='plotly_white',
            opacity=0.7,
        )
    else:
        fig = px.scatter(
            pca_df, 
            x='PC1', 
            y='PC2',
            title='PCA Visualization',
            template='plotly_white',
            opacity=0.7,
            color_discrete_sequence=['#3366CC']
        )
    
    # Add variance explained as annotation
    variance_explained = pca.explained_variance_ratio_
    fig.add_annotation(
        text=f'Explained variance: PC1 {variance_explained[0]:.2%}, PC2 {variance_explained[1]:.2%}',
        xref='paper', yref='paper',
        x=0.5, y=1.05,
        showarrow=False
    )
    
    fig.update_layout(
        autosize=True,
        height=600,
    )
    
    return fig


def create_feature_importance_plot(importance, feature_names, model_name):
    """
    Create a feature importance plot.
    
    Args:
        importance: Array of feature importance scores
        feature_names: List of feature names
        model_name: Name of the model
    
    Returns:
        Plotly figure
    """
    # Create a DataFrame for the feature importance
    df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importance
    })
    
    # Sort by importance
    df = df.sort_values('Importance', ascending=False)
    
    # Create the plot
    fig = px.bar(
        df,
        x='Importance',
        y='Feature',
        title=f'Feature Importance ({model_name})',
        template='plotly_white',
        orientation='h',
        color='Importance',
        color_continuous_scale='Blues',
    )
    
    fig.update_layout(
        autosize=True,
        height=max(400, len(feature_names) * 20),
        yaxis={'categoryorder': 'total ascending'},
    )
    
    return fig


def create_cluster_plot(df, labels, x_col, y_col, title="Cluster Visualization"):
    """
    Create a scatter plot showing clusters.
    
    Args:
        df: Pandas DataFrame
        labels: Cluster labels
        x_col: Column name for x-axis
        y_col: Column name for y-axis
        title: Plot title
    
    Returns:
        Plotly figure
    """
    # Create a new DataFrame with the data and cluster labels
    plot_df = pd.DataFrame({
        'x': df[x_col],
        'y': df[y_col],
        'Cluster': labels
    })
    
    # Convert cluster labels to strings for consistent coloring
    plot_df['Cluster'] = 'Cluster ' + plot_df['Cluster'].astype(str)
    
    fig = px.scatter(
        plot_df, 
        x='x', 
        y='y', 
        color='Cluster',
        title=title,
        template='plotly_white',
        opacity=0.7,
    )
    
    fig.update_layout(
        xaxis_title=x_col,
        yaxis_title=y_col,
        autosize=True,
        height=600,
    )
    
    return fig


def create_pairplot(df, vars=None, hue=None, max_cols=5):
    """
    Create a pairplot for numeric columns using Plotly.
    Note: This creates individual plots instead of a single figure due to Streamlit limitations.
    
    Args:
        df: Pandas DataFrame
        vars: List of columns to include (defaults to all numeric columns, limited to max_cols)
        hue: Column name for coloring points
        max_cols: Maximum number of columns to include
    
    Returns:
        List of Plotly figures
    """
    if vars is None:
        vars = df.select_dtypes(include=['int64', 'float64']).columns.tolist()[:max_cols]
    else:
        vars = vars[:max_cols]
    
    figures = []
    
    for i, x_col in enumerate(vars):
        for j, y_col in enumerate(vars):
            if i < j:  # Upper triangle only
                if hue and hue in df.columns:
                    fig = px.scatter(
                        df,
                        x=x_col,
                        y=y_col,
                        color=hue,
                        template='plotly_white',
                        opacity=0.7,
                    )
                else:
                    fig = px.scatter(
                        df,
                        x=x_col,
                        y=y_col,
                        template='plotly_white',
                        opacity=0.7,
                        color_discrete_sequence=['#3366CC']
                    )
                
                fig.update_layout(
                    xaxis_title=x_col,
                    yaxis_title=y_col,
                    height=300,
                    width=300,
                    margin=dict(l=0, r=0, t=20, b=0),
                )
                
                figures.append((f"{x_col} vs {y_col}", fig))
    
    return figures


def create_confusion_matrix_plot(cm, classes, normalize=False):
    """
    Create a confusion matrix plot using Plotly.
    
    Args:
        cm: Confusion matrix array
        classes: List of class names
        normalize: Whether to normalize the confusion matrix
    
    Returns:
        Plotly figure
    """
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        title = 'Normalized Confusion Matrix'
        format_str = '.2f'
    else:
        title = 'Confusion Matrix'
        format_str = 'd'
    
    fig = px.imshow(
        cm,
        x=classes,
        y=classes,
        color_continuous_scale='Blues',
        labels=dict(x="Predicted", y="True", color="Count"),
        text_auto=format_str,
        title=title,
    )
    
    fig.update_layout(
        autosize=True,
        height=500,
        xaxis_title="Predicted Label",
        yaxis_title="True Label",
    )
    
    return fig


def create_learning_curve_plot(train_sizes, train_scores, test_scores, title='Learning Curve'):
    """
    Create a learning curve plot using Plotly.
    
    Args:
        train_sizes: Array of training set sizes
        train_scores: Array of training scores
        test_scores: Array of test scores
        title: Plot title
    
    Returns:
        Plotly figure
    """
    # Calculate mean and std for train and test scores
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)
    test_std = np.std(test_scores, axis=1)
    
    # Create the plot
    fig = go.Figure()
    
    # Add training score
    fig.add_trace(go.Scatter(
        x=train_sizes,
        y=train_mean,
        mode='lines+markers',
        name='Training Score',
        line=dict(color='blue'),
        marker=dict(size=8, color='blue'),
    ))
    
    # Add training score error
    fig.add_trace(go.Scatter(
        x=np.concatenate([train_sizes, train_sizes[::-1]]),
        y=np.concatenate([train_mean + train_std, (train_mean - train_std)[::-1]]),
        fill='toself',
        fillcolor='rgba(0, 0, 255, 0.1)',
        line=dict(color='rgba(0, 0, 255, 0)'),
        name='Training Score ± 1 Std',
        showlegend=False,
    ))
    
    # Add test score
    fig.add_trace(go.Scatter(
        x=train_sizes,
        y=test_mean,
        mode='lines+markers',
        name='Cross-validation Score',
        line=dict(color='red'),
        marker=dict(size=8, color='red'),
    ))
    
    # Add test score error
    fig.add_trace(go.Scatter(
        x=np.concatenate([train_sizes, train_sizes[::-1]]),
        y=np.concatenate([test_mean + test_std, (test_mean - test_std)[::-1]]),
        fill='toself',
        fillcolor='rgba(255, 0, 0, 0.1)',
        line=dict(color='rgba(255, 0, 0, 0)'),
        name='Cross-validation Score ± 1 Std',
        showlegend=False,
    ))
    
    # Update layout
    fig.update_layout(
        title=title,
        xaxis_title='Training Examples',
        yaxis_title='Score',
        template='plotly_white',
        autosize=True,
        height=500,
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="right",
            x=0.99
        ),
    )
    
    return fig


def create_roc_curve_plot(fpr, tpr, auc_score, model_name):
    """
    Create an ROC curve plot using Plotly.
    
    Args:
        fpr: False positive rate array
        tpr: True positive rate array
        auc_score: Area under the curve score
        model_name: Name of the model
    
    Returns:
        Plotly figure
    """
    fig = go.Figure()
    
    # Add ROC curve
    fig.add_trace(go.Scatter(
        x=fpr,
        y=tpr,
        mode='lines',
        name=f'{model_name} (AUC = {auc_score:.3f})',
        line=dict(color='blue', width=2),
    ))
    
    # Add diagonal line (random classifier)
    fig.add_trace(go.Scatter(
        x=[0, 1],
        y=[0, 1],
        mode='lines',
        name='Random Classifier (AUC = 0.5)',
        line=dict(color='red', width=2, dash='dash'),
    ))
    
    # Update layout
    fig.update_layout(
        title='Receiver Operating Characteristic (ROC) Curve',
        xaxis_title='False Positive Rate',
        yaxis_title='True Positive Rate',
        template='plotly_white',
        autosize=True,
        height=500,
        legend=dict(
            yanchor="bottom",
            y=0.01,
            xanchor="right",
            x=0.99
        ),
    )
    
    return fig


def create_residuals_plot(y_true, y_pred, title='Residuals Plot'):
    """
    Create a residuals plot for regression models using Plotly.
    
    Args:
        y_true: True target values
        y_pred: Predicted target values
        title: Plot title
    
    Returns:
        Plotly figure
    """
    # Calculate residuals
    residuals = y_true - y_pred
    
    # Create residuals vs predicted plot
    fig = px.scatter(
        x=y_pred,
        y=residuals,
        title=title,
        template='plotly_white',
        opacity=0.7,
        color_discrete_sequence=['#3366CC']
    )
    
    # Add horizontal line at y=0
    fig.add_shape(
        type="line",
        x0=min(y_pred),
        y0=0,
        x1=max(y_pred),
        y1=0,
        line=dict(color="red", width=2, dash="dash"),
    )
    
    fig.update_layout(
        xaxis_title='Predicted Values',
        yaxis_title='Residuals',
        autosize=True,
        height=500,
    )
    
    return fig

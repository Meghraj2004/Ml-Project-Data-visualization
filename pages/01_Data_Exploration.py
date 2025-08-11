import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from utils.data_utils import get_data_summary, get_numeric_summary, get_categorical_summary, detect_data_problems
from utils.visualization_utils import (
    create_hist_plot, create_boxplot, create_countplot, create_scatter_plot,
    create_correlation_heatmap, create_pca_plot, create_pairplot
)

# Set page configuration
st.set_page_config(
    page_title="Data Exploration",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("📊 Data Exploration")

# Check if data is loaded
if 'data' not in st.session_state or st.session_state.data is None:
    st.warning("Please upload a dataset in the main page before exploring.")
    st.stop()

# Get data from session state
df = st.session_state.data
data_summary = get_data_summary(df)

# Sidebar
st.sidebar.header("Exploration Options")

# Data overview
with st.expander("Dataset Overview", expanded=True):
    st.subheader("Basic Information")
    
    # Display basic stats in columns
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Rows", df.shape[0])
    with col2:
        st.metric("Columns", df.shape[1])
    with col3:
        st.metric("Numeric Columns", len(data_summary['numeric_columns']))
    with col4:
        st.metric("Categorical Columns", len(data_summary['categorical_columns']))
    
    # Missing values
    st.subheader("Missing Values")
    missing_values = pd.DataFrame({
        'Column': data_summary['missing_values'].keys(),
        'Missing Count': data_summary['missing_values'].values(),
        'Missing Percentage': [count / df.shape[0] * 100 for count in data_summary['missing_values'].values()]
    })
    missing_values = missing_values.sort_values('Missing Count', ascending=False)
    
    if missing_values['Missing Count'].sum() > 0:
        st.dataframe(missing_values, use_container_width=True)
        
        # Plot missing values
        fig = px.bar(
            missing_values[missing_values['Missing Count'] > 0], 
            x='Column', 
            y='Missing Percentage',
            title='Missing Values by Column (%)',
            color='Missing Percentage',
            color_continuous_scale='Reds',
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No missing values found in the dataset!")
    
    # Data quality issues
    st.subheader("Data Quality Issues")
    data_problems = detect_data_problems(df)
    
    if (len(data_problems['missing_values']) > 0 or 
        len(data_problems['high_cardinality']) > 0 or 
        len(data_problems['skewed_columns']) > 0 or 
        len(data_problems['constant_columns']) > 0 or 
        data_problems['duplicate_rows'] > 0):
        
        col1, col2 = st.columns(2)
        
        with col1:
            if data_problems['duplicate_rows'] > 0:
                st.warning(f"Dataset contains {data_problems['duplicate_rows']} duplicate rows.")
            
            if len(data_problems['constant_columns']) > 0:
                st.warning(f"Constant columns: {', '.join(data_problems['constant_columns'])}")
        
        with col2:
            if len(data_problems['high_cardinality']) > 0:
                st.warning(f"High cardinality columns: {', '.join(data_problems['high_cardinality'].keys())}")
            
            if len(data_problems['skewed_columns']) > 0:
                st.warning(f"Highly skewed columns: {', '.join([f'{col} ({skew:.2f})' for col, skew in data_problems['skewed_columns'].items()])}")
    else:
        st.success("No major data quality issues detected!")

# Descriptive statistics
with st.expander("Descriptive Statistics", expanded=False):
    st.subheader("Numeric Columns Statistics")
    if len(data_summary['numeric_columns']) > 0:
        st.dataframe(df[data_summary['numeric_columns']].describe(), use_container_width=True)
    else:
        st.info("No numeric columns found in the dataset.")
    
    st.subheader("Categorical Columns Statistics")
    if len(data_summary['categorical_columns']) > 0:
        cat_stats = pd.DataFrame()
        
        for col in data_summary['categorical_columns']:
            value_counts = df[col].value_counts()
            unique_count = len(value_counts)
            top_value = value_counts.index[0] if not value_counts.empty else None
            top_count = value_counts.iloc[0] if not value_counts.empty else None
            missing = df[col].isna().sum()
            
            cat_stats = pd.concat([cat_stats, pd.DataFrame({
                'Column': [col],
                'Unique Values': [unique_count],
                'Most Common': [top_value],
                'Most Common Count': [top_count],
                'Most Common %': [top_count / len(df) * 100 if top_count else 0],
                'Missing Values': [missing],
                'Missing %': [missing / len(df) * 100]
            })], ignore_index=True)
        
        st.dataframe(cat_stats, use_container_width=True)
    else:
        st.info("No categorical columns found in the dataset.")

# Individual column analysis
with st.expander("Column Analysis", expanded=True):
    st.subheader("Individual Column Analysis")
    
    # Select column to analyze
    selected_column = st.selectbox("Select a column to analyze", df.columns.tolist())
    
    if selected_column:
        col_type = df[selected_column].dtype
        
        # Display column info
        st.write(f"**Column Type:** {col_type}")
        st.write(f"**Unique Values:** {df[selected_column].nunique()}")
        st.write(f"**Missing Values:** {df[selected_column].isna().sum()} ({df[selected_column].isna().sum() / len(df) * 100:.2f}%)")
        
        # Visualizations based on column type
        if col_type in ['int64', 'float64']:
            # Numeric column analysis
            summary = get_numeric_summary(df, selected_column)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Summary Statistics:**")
                stats_df = pd.DataFrame({
                    'Statistic': ['Min', 'Max', 'Mean', 'Median', 'Std Dev', 'Skewness', 'Kurtosis'],
                    'Value': [
                        summary['min'],
                        summary['max'],
                        summary['mean'],
                        summary['median'],
                        summary['std'],
                        summary['skew'],
                        summary['kurtosis']
                    ]
                })
                st.dataframe(stats_df, use_container_width=True)
            
            with col2:
                hist_fig = create_hist_plot(df, selected_column)
                st.plotly_chart(hist_fig, use_container_width=True)
            
            box_fig = create_boxplot(df, selected_column)
            st.plotly_chart(box_fig, use_container_width=True)
            
            # Optional correlation with other numeric columns
            st.subheader(f"Correlation with other numeric columns")
            numeric_cols = [col for col in data_summary['numeric_columns'] if col != selected_column]
            
            if numeric_cols:
                corr_series = df[numeric_cols].corrwith(df[selected_column]).sort_values(ascending=False)
                corr_df = pd.DataFrame({'Column': corr_series.index, 'Correlation': corr_series.values})
                
                corr_fig = px.bar(
                    corr_df, 
                    x='Column', 
                    y='Correlation',
                    title=f'Correlation with {selected_column}',
                    color='Correlation',
                    color_continuous_scale='RdBu_r',
                    range_color=[-1, 1]
                )
                st.plotly_chart(corr_fig, use_container_width=True)
                
                # Scatter plot with highest correlated column
                if len(corr_df) > 0:
                    highest_corr_col = corr_df.iloc[0]['Column']
                    if abs(corr_df.iloc[0]['Correlation']) > 0.1:  # Only show if there's some correlation
                        scatter_fig = create_scatter_plot(df, highest_corr_col, selected_column)
                        st.plotly_chart(scatter_fig, use_container_width=True)
            else:
                st.info("No other numeric columns available for correlation analysis.")
                
        else:
            # Categorical column analysis
            summary = get_categorical_summary(df, selected_column)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Summary Statistics:**")
                stats_df = pd.DataFrame({
                    'Statistic': ['Unique Values', 'Most Common', 'Most Common Count', 'Missing Values', 'Missing Percent'],
                    'Value': [
                        summary['unique_values'],
                        summary['most_common'],
                        summary['most_common_count'],
                        summary['missing'],
                        f"{summary['missing_percent']:.2f}%"
                    ]
                })
                st.dataframe(stats_df, use_container_width=True)
            
            with col2:
                # Show top N categories
                top_n = st.slider("Show top N categories:", min_value=5, max_value=min(30, df[selected_column].nunique()), value=10)
                
                count_fig = create_countplot(df, selected_column)
                st.plotly_chart(count_fig, use_container_width=True)
            
            # Relationship with target if available
            if 'target_column' in st.session_state and st.session_state.target_column != 'None' and st.session_state.target_column != selected_column:
                st.subheader(f"Relationship with {st.session_state.target_column}")
                
                if df[st.session_state.target_column].dtype in ['int64', 'float64']:
                    # Target is numeric, show boxplot by category
                    box_by_cat_fig = px.box(
                        df, 
                        x=selected_column, 
                        y=st.session_state.target_column,
                        title=f'{st.session_state.target_column} by {selected_column}',
                        color=selected_column
                    )
                    st.plotly_chart(box_by_cat_fig, use_container_width=True)
                else:
                    # Target is categorical, show stacked bars
                    crosstab = pd.crosstab(
                        df[selected_column], 
                        df[st.session_state.target_column],
                        normalize='index'
                    )
                    
                    stacked_bar_fig = px.bar(
                        crosstab, 
                        barmode='stack',
                        title=f'Distribution of {st.session_state.target_column} by {selected_column}'
                    )
                    st.plotly_chart(stacked_bar_fig, use_container_width=True)

# Correlation analysis
with st.expander("Correlation Analysis", expanded=False):
    st.subheader("Correlation Matrix")
    
    if len(data_summary['numeric_columns']) > 1:
        # Option to select specific columns
        all_cols = st.checkbox("Use all numeric columns", value=True)
        
        if all_cols:
            selected_cols = data_summary['numeric_columns']
        else:
            selected_cols = st.multiselect(
                "Select columns for correlation analysis",
                options=data_summary['numeric_columns'],
                default=data_summary['numeric_columns'][:min(5, len(data_summary['numeric_columns']))]
            )
        
        if len(selected_cols) > 1:
            corr_fig = create_correlation_heatmap(df, selected_cols)
            st.plotly_chart(corr_fig, use_container_width=True)
        else:
            st.warning("Please select at least 2 columns for correlation analysis.")
    else:
        st.info("Not enough numeric columns for correlation analysis.")

# Pair plots
with st.expander("Feature Relationships", expanded=False):
    st.subheader("Feature Relationships")
    
    if len(data_summary['numeric_columns']) > 1:
        # Option to select specific columns for pair plot
        st.write("Select columns for feature relationship visualization:")
        
        # Limit to 5 columns for better visualization
        default_cols = data_summary['numeric_columns'][:min(4, len(data_summary['numeric_columns']))]
        pair_cols = st.multiselect(
            "Select columns (max 5 recommended)",
            options=data_summary['numeric_columns'],
            default=default_cols
        )
        
        # Option to color by a categorical column
        color_col = None
        if len(data_summary['categorical_columns']) > 0:
            color_col = st.selectbox(
                "Color points by (optional)",
                options=['None'] + data_summary['categorical_columns']
            )
            
            if color_col == 'None':
                color_col = None
        
        if len(pair_cols) > 1:
            if len(pair_cols) <= 5:
                # Create pairplot figures
                st.subheader("Pairwise Relationships")
                
                # Create a grid for the plots
                col_pairs = create_pairplot(df, pair_cols, color_col)
                
                # Display the plots in a grid
                for i in range(0, len(col_pairs), 3):
                    cols = st.columns(min(3, len(col_pairs) - i))
                    for j in range(min(3, len(col_pairs) - i)):
                        title, fig = col_pairs[i + j]
                        with cols[j]:
                            st.caption(title)
                            st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("Too many columns selected. Please select 5 or fewer columns for better visualization.")
        else:
            st.warning("Please select at least 2 columns for pairwise visualization.")
    else:
        st.info("Not enough numeric columns for feature relationship visualization.")

# Dimensionality reduction visualization
with st.expander("Dimensionality Reduction", expanded=False):
    st.subheader("PCA Visualization")
    
    if len(data_summary['numeric_columns']) > 2:
        # Option to color by categorical variable
        color_col = None
        if len(data_summary['categorical_columns']) > 0:
            color_options = ['None'] + data_summary['categorical_columns']
            color_col = st.selectbox(
                "Color points by",
                options=color_options,
                index=0  # Default to 'None'
            )
            
            if color_col == 'None':
                color_col = None
        
        # Create PCA plot
        pca_fig = create_pca_plot(df, color_col)
        
        if pca_fig is not None:
            st.plotly_chart(pca_fig, use_container_width=True)
            st.info("Principal Component Analysis (PCA) reduces the dimensionality of data while preserving as much variance as possible. Points that are close in this plot are similar across multiple features.")
        else:
            st.warning("Could not create PCA plot. Make sure you have at least 2 numeric columns with variance.")
    else:
        st.info("Not enough numeric columns for PCA visualization. At least 3 numeric columns are required.")

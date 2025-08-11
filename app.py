import streamlit as st
import pandas as pd
import io
import os
from utils.data_utils import process_uploaded_file

# Set page configuration
st.set_page_config(
    page_title="ML Explorer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state variables if they don't exist
if 'data' not in st.session_state:
    st.session_state.data = None
if 'filename' not in st.session_state:
    st.session_state.filename = None
if 'uploaded_file_timestamp' not in st.session_state:
    st.session_state.uploaded_file_timestamp = None
if 'target_column' not in st.session_state:
    st.session_state.target_column = None
if 'task_type' not in st.session_state:
    st.session_state.task_type = None
if 'numeric_columns' not in st.session_state:
    st.session_state.numeric_columns = []
if 'categorical_columns' not in st.session_state:
    st.session_state.categorical_columns = []

# Title and description
st.title("📊 Machine Learning Explorer")
st.markdown("""
This application provides a comprehensive suite of tools for exploring data and building machine learning models:
- **Data Exploration & Visualization**: Understand your data through statistics and visualizations
- **Supervised Learning**: Train classification and regression models
- **Unsupervised Learning**: Discover patterns using clustering and association rules
""")

# File uploader in the sidebar
st.sidebar.header("Upload Dataset")
uploaded_file = st.sidebar.file_uploader("Choose a CSV file", type="csv", accept_multiple_files=False, key="file_uploader")

# Display information about file upload issues
with st.sidebar.expander("Having trouble uploading?", expanded=False):
    st.info("""
    If you're experiencing issues uploading files:
    1. Try using a smaller CSV file (under 200MB)
    2. Make sure the file is in valid CSV format
    3. Try refreshing the page
    """)

# Process the uploaded file
if uploaded_file is not None:
    # Check if this is a new file or the same file updated
    file_timestamp = uploaded_file.getvalue()
    
    if (st.session_state.filename != uploaded_file.name or 
        st.session_state.uploaded_file_timestamp != file_timestamp):
        
        with st.spinner('Processing data...'):
            # Update session state
            st.session_state.filename = uploaded_file.name
            st.session_state.uploaded_file_timestamp = file_timestamp
            
            # Process the file and update session state
            success, message, df = process_uploaded_file(uploaded_file)
            
            if success:
                st.session_state.data = df
                st.session_state.numeric_columns = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
                st.session_state.categorical_columns = df.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
                st.session_state.target_column = None  # Reset target column when uploading new data
                st.session_state.task_type = None  # Reset task type when uploading new data
                st.success(f"Successfully loaded data: {uploaded_file.name}")
                st.rerun()  # Rerun to refresh UI with new data
            else:
                st.error(message)

# If no data is loaded, show instructions
if st.session_state.data is None:
    st.info("👆 Please upload a CSV file to get started!")
    
    # Sample datasets section
    st.markdown("### Sample Datasets")
    st.markdown("""
    If you don't have a dataset ready, you can use these well-known datasets:
    - [Iris Dataset](https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data) - Classification
    - [Boston Housing](https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv) - Regression
    - [Wine Dataset](https://archive.ics.uci.edu/ml/machine-learning-databases/wine/wine.data) - Classification/Clustering
    - [Mall Customers](https://raw.githubusercontent.com/SteffiPeTaffy/machineLearningAZ/master/datasets/Mall_Customers.csv) - Clustering
    
    Download one of these datasets and upload it using the sidebar to explore the app's features.
    """)
else:
    # Display dataset information
    st.header("Dataset Overview")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Rows", st.session_state.data.shape[0])
    with col2:
        st.metric("Columns", st.session_state.data.shape[1])
    with col3:
        st.metric("Missing Values", st.session_state.data.isna().sum().sum())
    
    # Show the first few rows of the data
    st.subheader("Data Preview")
    st.dataframe(st.session_state.data.head(10), use_container_width=True)
    
    # Show data types
    st.subheader("Data Types")
    dtypes_df = pd.DataFrame(st.session_state.data.dtypes, columns=['Data Type'])
    dtypes_df = dtypes_df.reset_index().rename(columns={'index': 'Column'})
    st.dataframe(dtypes_df, use_container_width=True)
    
    # Target column selection
    st.sidebar.header("Model Settings")
    target_options = ['None'] + list(st.session_state.data.columns)
    st.session_state.target_column = st.sidebar.selectbox(
        "Select Target Column for Modeling",
        options=target_options,
        index=0  # Default to 'None'
    )
    
    if st.session_state.target_column != 'None':
        # Determine task type based on the target column
        if st.session_state.data[st.session_state.target_column].dtype == 'object' or len(st.session_state.data[st.session_state.target_column].unique()) < 10:
            task_options = ['Classification']
        else:
            task_options = ['Regression']
        
        # Let user override the task type
        st.session_state.task_type = st.sidebar.radio(
            "Select Task Type",
            options=task_options
        )
        
        st.sidebar.success(f"Selected target: {st.session_state.target_column} for {st.session_state.task_type}")
    
    # Instructions to navigate to other pages
    st.markdown("""
    ### Next Steps
    
    Use the navigation menu on the left to explore:
    
    1. **Data Exploration**: Analyze your data with statistics and visualizations
    2. **Supervised Learning**: Train and evaluate classification or regression models
    3. **Unsupervised Learning**: Discover patterns with clustering and association rules
    """)

# Footer
st.markdown("---")
st.markdown("Made with Streamlit ❤️")

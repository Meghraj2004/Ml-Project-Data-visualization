import pandas as pd
import numpy as np
import io
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler


def process_uploaded_file(uploaded_file):
    """
    Process the uploaded CSV file and return a pandas DataFrame.
    
    Args:
        uploaded_file: The uploaded file object
    
    Returns:
        tuple: (success, message, dataframe)
    """
    try:
        # Get file content as bytes
        file_content = uploaded_file.getvalue()
        
        # Safely read CSV file with error handling for different encodings
        try:
            # Try UTF-8 first (most common)
            df = pd.read_csv(io.BytesIO(file_content), encoding='utf-8')
        except UnicodeDecodeError:
            try:
                # Try latin1 (generally works as fallback)
                df = pd.read_csv(io.BytesIO(file_content), encoding='latin1')
            except Exception:
                # If all fails, try to detect encoding
                df = pd.read_csv(io.BytesIO(file_content), encoding='iso-8859-1')
        
        # Basic validation
        if df.empty:
            return False, "The uploaded file is empty", None
        
        if df.shape[1] < 2:
            return False, "The dataset must have at least 2 columns", None
        
        # Return success
        return True, "File processed successfully", df
    
    except pd.errors.ParserError:
        return False, "Error parsing CSV file. Please ensure it's a valid CSV format.", None
    except Exception as e:
        return False, f"Error processing file: {str(e)}", None


def get_data_summary(df):
    """
    Generate a summary of the dataframe.
    
    Args:
        df: Pandas DataFrame
    
    Returns:
        dict: Summary statistics and information
    """
    if df is None:
        return {}
    
    summary = {
        'shape': df.shape,
        'columns': df.columns.tolist(),
        'dtypes': df.dtypes.apply(lambda x: str(x)).to_dict(),
        'missing_values': df.isna().sum().to_dict(),
        'numeric_columns': df.select_dtypes(include=['int64', 'float64']).columns.tolist(),
        'categorical_columns': df.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
    }
    
    return summary


def get_numeric_summary(df, column):
    """
    Generate summary statistics for a numeric column.
    
    Args:
        df: Pandas DataFrame
        column: Column name
    
    Returns:
        dict: Summary statistics
    """
    if column not in df.columns or df[column].dtype not in ['int64', 'float64']:
        return {}
    
    stats = {
        'min': df[column].min(),
        'max': df[column].max(),
        'mean': df[column].mean(),
        'median': df[column].median(),
        'std': df[column].std(),
        'skew': df[column].skew(),
        'kurtosis': df[column].kurtosis(),
        'missing': df[column].isna().sum(),
        'missing_percent': (df[column].isna().sum() / len(df)) * 100
    }
    
    return stats


def get_categorical_summary(df, column):
    """
    Generate summary statistics for a categorical column.
    
    Args:
        df: Pandas DataFrame
        column: Column name
    
    Returns:
        dict: Summary statistics
    """
    if column not in df.columns or df[column].dtype not in ['object', 'category', 'bool']:
        return {}
    
    value_counts = df[column].value_counts()
    stats = {
        'unique_values': df[column].nunique(),
        'most_common': value_counts.index[0] if not value_counts.empty else None,
        'most_common_count': value_counts.iloc[0] if not value_counts.empty else None,
        'missing': df[column].isna().sum(),
        'missing_percent': (df[column].isna().sum() / len(df)) * 100
    }
    
    return stats


def preprocess_data(df, target_column=None, categorical_encoding='label', scaling='standard'):
    """
    Preprocess data for machine learning models.
    
    Args:
        df: Pandas DataFrame
        target_column: Target column name
        categorical_encoding: Encoding method for categorical features ('label' or 'onehot')
        scaling: Scaling method for numeric features ('standard', 'minmax', or None)
          If None is passed, no scaling will be applied.
    
    Returns:
        tuple: (X, y, feature_names, encoders_dict)
    """
    # If scaling is None, set it to a string value that indicates no scaling
    if scaling is None:
        scaling = 'none'
    # Create a copy to avoid modifying the original dataframe
    data = df.copy()
    
    # Handle missing values
    for col in data.columns:
        if data[col].dtype in ['int64', 'float64']:
            data[col].fillna(data[col].median(), inplace=True)
        else:
            data[col].fillna(data[col].mode()[0] if not data[col].mode().empty else 'Unknown', inplace=True)
    
    # Split features and target
    if target_column and target_column in data.columns:
        X = data.drop(columns=[target_column])
        y = data[target_column]
    else:
        X = data
        y = None
    
    # Initialize dictionaries to store encoders and scalers
    encoders_dict = {}
    
    # Process categorical features
    cat_columns = X.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
    
    if categorical_encoding == 'label':
        for col in cat_columns:
            encoder = LabelEncoder()
            X[col] = encoder.fit_transform(X[col])
            encoders_dict[f'encoder_{col}'] = encoder
    elif categorical_encoding == 'onehot':
        X = pd.get_dummies(X, columns=cat_columns, drop_first=True)
    
    # Scale numeric features
    num_columns = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    if scaling == 'standard' and num_columns:
        scaler = StandardScaler()
        X[num_columns] = scaler.fit_transform(X[num_columns])
        encoders_dict['scaler'] = scaler
    elif scaling == 'minmax' and num_columns:
        scaler = MinMaxScaler()
        X[num_columns] = scaler.fit_transform(X[num_columns])
        encoders_dict['scaler'] = scaler
    
    # Convert target to numeric for classification
    if y is not None and y.dtype == 'object':
        target_encoder = LabelEncoder()
        y = target_encoder.fit_transform(y)
        encoders_dict['target_encoder'] = target_encoder
    
    return X, y, X.columns.tolist(), encoders_dict


def detect_data_problems(df):
    """
    Detect potential problems in the data.
    
    Args:
        df: Pandas DataFrame
    
    Returns:
        dict: Dictionary of detected issues
    """
    problems = {
        'missing_values': {},
        'high_cardinality': {},
        'skewed_columns': {},
        'constant_columns': [],
        'duplicate_rows': 0
    }
    
    # Check for missing values
    missing = df.isna().sum()
    missing_pct = (missing / len(df)) * 100
    for col, pct in missing_pct.items():
        if pct > 0:
            problems['missing_values'][col] = pct
    
    # Check for high cardinality
    for col in df.select_dtypes(include=['object', 'category']).columns:
        cardinality = df[col].nunique()
        if cardinality > 10 and cardinality / len(df) > 0.1:
            problems['high_cardinality'][col] = cardinality
    
    # Check for skewed numeric columns
    for col in df.select_dtypes(include=['int64', 'float64']).columns:
        skew = df[col].skew()
        if abs(skew) > 1:
            problems['skewed_columns'][col] = skew
    
    # Check for constant columns
    for col in df.columns:
        if df[col].nunique() == 1:
            problems['constant_columns'].append(col)
    
    # Check for duplicate rows
    problems['duplicate_rows'] = df.duplicated().sum()
    
    return problems

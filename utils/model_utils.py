import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, learning_curve
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    mean_squared_error, mean_absolute_error, r2_score, confusion_matrix,
    classification_report, roc_curve
)
from sklearn.preprocessing import LabelEncoder

# Classification models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

# Regression models
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR

# Clustering models
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score

# Association rule mining
from mlxtend.frequent_patterns import apriori
from mlxtend.frequent_patterns import association_rules


def get_classifier_models():
    """
    Get a dictionary of classification models.
    
    Returns:
        dict: Dictionary of model name -> model instance
    """
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(random_state=42),
        'SVM': SVC(probability=True, random_state=42),
        'KNN': KNeighborsClassifier()
    }
    return models


def get_regressor_models():
    """
    Get a dictionary of regression models.
    
    Returns:
        dict: Dictionary of model name -> model instance
    """
    models = {
        'Linear Regression': LinearRegression(),
        'Decision Tree': DecisionTreeRegressor(random_state=42),
        'Random Forest': RandomForestRegressor(random_state=42),
        'SVR': SVR()
    }
    return models


def get_clustering_models():
    """
    Get a dictionary of clustering models.
    
    Returns:
        dict: Dictionary of model name -> model instance
    """
    models = {
        'K-Means': KMeans(random_state=42),
        'Hierarchical Clustering': AgglomerativeClustering()
    }
    return models


def evaluate_classification_model(model, X_train, X_test, y_train, y_test):
    """
    Train and evaluate a classification model.
    
    Args:
        model: Model instance
        X_train: Training features
        X_test: Test features
        y_train: Training targets
        y_test: Test targets
    
    Returns:
        dict: Dictionary of evaluation metrics
    """
    # Train the model
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None
    
    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, average='weighted'),
        'recall': recall_score(y_test, y_pred, average='weighted'),
        'f1': f1_score(y_test, y_pred, average='weighted'),
        'confusion_matrix': confusion_matrix(y_test, y_pred),
        'class_report': classification_report(y_test, y_pred, output_dict=True)
    }
    
    # Calculate ROC-AUC if binary classification or if predict_proba is available
    if len(np.unique(y_test)) == 2 and y_prob is not None:
        fpr, tpr, _ = roc_curve(y_test, y_prob[:, 1])
        metrics['roc_auc'] = roc_auc_score(y_test, y_prob[:, 1])
        metrics['fpr'] = fpr
        metrics['tpr'] = tpr
    
    # Get feature importance if available
    if hasattr(model, 'feature_importances_'):
        metrics['feature_importances'] = model.feature_importances_
    elif hasattr(model, 'coef_'):
        metrics['feature_importances'] = np.abs(model.coef_).mean(axis=0) if len(model.coef_.shape) > 1 else np.abs(model.coef_)
    else:
        metrics['feature_importances'] = None
    
    return metrics


def evaluate_regression_model(model, X_train, X_test, y_train, y_test):
    """
    Train and evaluate a regression model.
    
    Args:
        model: Model instance
        X_train: Training features
        X_test: Test features
        y_train: Training targets
        y_test: Test targets
    
    Returns:
        dict: Dictionary of evaluation metrics
    """
    # Train the model
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    metrics = {
        'mse': mean_squared_error(y_test, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
        'mae': mean_absolute_error(y_test, y_pred),
        'r2': r2_score(y_test, y_pred),
        'predictions': {
            'y_true': y_test,
            'y_pred': y_pred
        }
    }
    
    # Get feature importance if available
    if hasattr(model, 'feature_importances_'):
        metrics['feature_importances'] = model.feature_importances_
    elif hasattr(model, 'coef_'):
        metrics['feature_importances'] = np.abs(model.coef_)
    else:
        metrics['feature_importances'] = None
    
    return metrics


def compute_learning_curve(model, X, y, cv=5, train_sizes=np.linspace(0.1, 1.0, 5)):
    """
    Compute learning curve for a model.
    
    Args:
        model: Model instance
        X: Features
        y: Targets
        cv: Number of cross-validation folds
        train_sizes: Array of training set sizes
    
    Returns:
        tuple: (train_sizes, train_scores, test_scores)
    """
    train_sizes, train_scores, test_scores = learning_curve(
        model, X, y, cv=cv, train_sizes=train_sizes, n_jobs=-1, random_state=42
    )
    
    return train_sizes, train_scores, test_scores


def perform_clustering(model, X, n_clusters=None):
    """
    Perform clustering on data.
    
    Args:
        model: Clustering model instance
        X: Features
        n_clusters: Number of clusters
    
    Returns:
        dict: Dictionary with cluster labels and metrics
    """
    # Set n_clusters if provided
    if n_clusters is not None:
        if hasattr(model, 'n_clusters'):
            model.n_clusters = n_clusters
        elif hasattr(model, 'n_components'):
            model.n_components = n_clusters
    
    # Fit the model
    labels = model.fit_predict(X)
    
    # Calculate silhouette score
    if len(np.unique(labels)) > 1 and len(np.unique(labels)) < len(X):
        silhouette = silhouette_score(X, labels)
    else:
        silhouette = None
    
    # Get cluster centers if available
    centers = model.cluster_centers_ if hasattr(model, 'cluster_centers_') else None
    
    return {
        'labels': labels,
        'silhouette_score': silhouette,
        'cluster_centers': centers,
        'n_clusters': len(np.unique(labels))
    }


def mine_association_rules(df, min_support=0.1, min_confidence=0.5):
    """
    Mine association rules from categorical data.
    
    Args:
        df: Pandas DataFrame with categorical variables
        min_support: Minimum support threshold
        min_confidence: Minimum confidence threshold
    
    Returns:
        tuple: (frequent_itemsets, rules)
    """
    # Encode categorical data to binary format (one-hot encoding)
    categorical_cols = df.select_dtypes(include=['object', 'category', 'bool']).columns
    df_encoded = pd.get_dummies(df[categorical_cols])
    
    # Find frequent itemsets
    frequent_itemsets = apriori(df_encoded, min_support=min_support, use_colnames=True)
    
    # No frequent itemsets found
    if frequent_itemsets.empty:
        return frequent_itemsets, pd.DataFrame()
    
    # Generate association rules
    rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)
    
    return frequent_itemsets, rules


def get_model_hyperparameters(model_name, model_type='classification'):
    """
    Get hyperparameters for a specific model.
    
    Args:
        model_name: Name of the model
        model_type: Type of the model ('classification', 'regression', or 'clustering')
    
    Returns:
        dict: Dictionary of hyperparameter name -> (range, description, type)
    """
    params = {}
    
    # Classification models
    if model_type == 'classification':
        if model_name == 'Logistic Regression':
            params = {
                'C': ([0.001, 0.01, 0.1, 1, 10, 100], 'Regularization strength (inverse)', 'float'),
                'solver': (['liblinear', 'lbfgs', 'newton-cg', 'sag', 'saga'], 'Algorithm for optimization', 'categorical'),
                'max_iter': ([100, 200, 500, 1000, 2000], 'Maximum iterations', 'int')
            }
        elif model_name == 'Decision Tree':
            params = {
                'max_depth': ([None, 5, 10, 15, 20, 25], 'Maximum depth of the tree', 'int_none'),
                'min_samples_split': ([2, 5, 10, 20], 'Minimum samples required to split a node', 'int'),
                'min_samples_leaf': ([1, 2, 4, 8], 'Minimum samples required at a leaf node', 'int'),
                'criterion': (['gini', 'entropy'], 'Function to measure the quality of a split', 'categorical')
            }
        elif model_name == 'Random Forest':
            params = {
                'n_estimators': ([10, 50, 100, 200, 500], 'Number of trees in the forest', 'int'),
                'max_depth': ([None, 5, 10, 15, 20], 'Maximum depth of the trees', 'int_none'),
                'min_samples_split': ([2, 5, 10], 'Minimum samples required to split a node', 'int'),
                'min_samples_leaf': ([1, 2, 4], 'Minimum samples required at a leaf node', 'int')
            }
        elif model_name == 'SVM':
            params = {
                'C': ([0.1, 1, 10, 100], 'Regularization parameter', 'float'),
                'kernel': (['linear', 'poly', 'rbf', 'sigmoid'], 'Kernel type', 'categorical'),
                'gamma': (['scale', 'auto', 0.1, 1, 10], 'Kernel coefficient', 'mixed')
            }
        elif model_name == 'KNN':
            params = {
                'n_neighbors': ([3, 5, 7, 9, 11, 15], 'Number of neighbors', 'int'),
                'weights': (['uniform', 'distance'], 'Weight function used in prediction', 'categorical'),
                'algorithm': (['auto', 'ball_tree', 'kd_tree', 'brute'], 'Algorithm used to compute nearest neighbors', 'categorical')
            }
    
    # Regression models
    elif model_type == 'regression':
        if model_name == 'Linear Regression':
            params = {
                'fit_intercept': ([True, False], 'Whether to calculate the intercept', 'bool'),
                'normalize': ([True, False], 'Whether to normalize the data', 'bool')
            }
        elif model_name == 'Decision Tree':
            params = {
                'max_depth': ([None, 5, 10, 15, 20, 25], 'Maximum depth of the tree', 'int_none'),
                'min_samples_split': ([2, 5, 10, 20], 'Minimum samples required to split a node', 'int'),
                'min_samples_leaf': ([1, 2, 4, 8], 'Minimum samples required at a leaf node', 'int'),
                'criterion': (['mse', 'friedman_mse', 'mae'], 'Function to measure the quality of a split', 'categorical')
            }
        elif model_name == 'Random Forest':
            params = {
                'n_estimators': ([10, 50, 100, 200, 500], 'Number of trees in the forest', 'int'),
                'max_depth': ([None, 5, 10, 15, 20], 'Maximum depth of the trees', 'int_none'),
                'min_samples_split': ([2, 5, 10], 'Minimum samples required to split a node', 'int'),
                'min_samples_leaf': ([1, 2, 4], 'Minimum samples required at a leaf node', 'int')
            }
        elif model_name == 'SVR':
            params = {
                'C': ([0.1, 1, 10, 100], 'Regularization parameter', 'float'),
                'kernel': (['linear', 'poly', 'rbf', 'sigmoid'], 'Kernel type', 'categorical'),
                'gamma': (['scale', 'auto', 0.1, 1, 10], 'Kernel coefficient', 'mixed'),
                'epsilon': ([0.01, 0.1, 0.2, 0.5], 'Epsilon in the epsilon-SVR model', 'float')
            }
    
    # Clustering models
    elif model_type == 'clustering':
        if model_name == 'K-Means':
            params = {
                'n_clusters': ([2, 3, 4, 5, 6, 7, 8], 'Number of clusters', 'int'),
                'init': (['k-means++', 'random'], 'Method for initialization', 'categorical'),
                'max_iter': ([100, 200, 300, 500], 'Maximum number of iterations', 'int')
            }
        elif model_name == 'Hierarchical Clustering':
            params = {
                'n_clusters': ([2, 3, 4, 5, 6, 7, 8], 'Number of clusters', 'int'),
                'linkage': (['ward', 'complete', 'average', 'single'], 'Linkage criterion', 'categorical'),
                'affinity': (['euclidean', 'l1', 'l2', 'manhattan', 'cosine'], 'Metric used to compute the linkage', 'categorical')
            }
    
    return params

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import time
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from utils.data_utils import preprocess_data
from utils.model_utils import (
    get_classifier_models, get_regressor_models, evaluate_classification_model,
    evaluate_regression_model, compute_learning_curve, get_model_hyperparameters
)
from utils.visualization_utils import (
    create_feature_importance_plot, create_confusion_matrix_plot,
    create_learning_curve_plot, create_roc_curve_plot, create_residuals_plot
)

# Set page configuration
st.set_page_config(
    page_title="Supervised Learning",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🤖 Supervised Learning")

# Check if data is loaded
if 'data' not in st.session_state or st.session_state.data is None:
    st.warning("Please upload a dataset in the main page before exploring supervised learning.")
    st.stop()

# Check if a target column is selected
if 'target_column' not in st.session_state or st.session_state.target_column == 'None':
    st.warning("Please select a target column in the main page before exploring supervised learning.")
    st.stop()

# Get data from session state
df = st.session_state.data
target_column = st.session_state.target_column
task_type = st.session_state.task_type

# Display task information
st.write(f"**Selected Target:** {target_column}")
st.write(f"**Task Type:** {task_type}")

# Sidebar options
st.sidebar.header("Model Settings")

# Initialize state for model results if not exists
if 'model_results' not in st.session_state:
    st.session_state.model_results = {}

# Train-test split settings
test_size = st.sidebar.slider("Test Set Size (%)", min_value=10, max_value=50, value=20, step=5) / 100
random_state = st.sidebar.number_input("Random Seed", value=42, min_value=0, max_value=1000, step=1)

# Preprocessing options
preprocessing_options = st.sidebar.expander("Preprocessing Options", expanded=False)
with preprocessing_options:
    categorical_encoding = st.radio(
        "Categorical Encoding Method",
        options=['label', 'onehot'],
        format_func=lambda x: "Label Encoding" if x == 'label' else "One-Hot Encoding"
    )
    
    scaling = st.radio(
        "Feature Scaling Method",
        options=['none', 'standard', 'minmax'],
        format_func=lambda x: "No Scaling" if x == 'none' else ("Standard Scaling" if x == 'standard' else "Min-Max Scaling")
    )
    
    handle_imbalance = st.checkbox("Handle Class Imbalance", value=False)

# Feature selection
feature_selection = st.sidebar.expander("Feature Selection", expanded=False)
with feature_selection:
    # Default: all feature columns except target
    available_features = [col for col in df.columns if col != target_column]
    selected_features = st.multiselect(
        "Select Features (default: all)",
        options=available_features,
        default=available_features
    )
    
    if not selected_features:
        selected_features = available_features
        st.info("Using all available features since none were selected.")

# Main panel
# Data overview
with st.expander("Data Overview", expanded=False):
    st.subheader("Dataset Preview with Selected Features")
    # Show both features and target
    columns_to_show = selected_features + [target_column]
    st.dataframe(df[columns_to_show].head(10), use_container_width=True)
    
    # Show target distribution
    st.subheader("Target Distribution")
    
    if df[target_column].dtype in ['int64', 'float64'] and task_type == 'Regression':
        # For regression tasks, show histogram of target
        fig = px.histogram(
            df, 
            x=target_column,
            title=f'Distribution of {target_column}',
            marginal='box',
            template='plotly_white',
            color_discrete_sequence=['#3366CC']
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        # For classification tasks, show count plot
        value_counts = df[target_column].value_counts().reset_index()
        value_counts.columns = [target_column, 'count']
        
        fig = px.bar(
            value_counts, 
            x=target_column, 
            y='count',
            title=f'Distribution of {target_column}',
            template='plotly_white',
            color=target_column
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Check for class imbalance
        if len(value_counts) > 1:
            min_class_pct = value_counts['count'].min() / value_counts['count'].sum() * 100
            if min_class_pct < 10:
                st.warning(f"Class imbalance detected: The minority class represents only {min_class_pct:.1f}% of the data.")
                st.info("Consider checking 'Handle Class Imbalance' in the preprocessing options.")

# Model selection
st.subheader("Model Selection and Training")

if task_type == 'Classification':
    # Classification models
    models = get_classifier_models()
    selected_model = st.selectbox("Select a Classification Model", list(models.keys()))
else:
    # Regression models
    models = get_regressor_models()
    selected_model = st.selectbox("Select a Regression Model", list(models.keys()))

# Get the selected model
model = models[selected_model]

# Hyperparameter customization
with st.expander("Hyperparameter Tuning", expanded=False):
    st.subheader(f"Customize {selected_model} Hyperparameters")
    
    model_params = get_model_hyperparameters(selected_model, task_type.lower())
    
    custom_params = {}
    for param_name, (param_range, description, param_type) in model_params.items():
        if param_type == 'float':
            # For float parameters, use a slider with log scale if range is wide
            log_scale = max(param_range) / min(param_range) > 100
            min_val = float(min(param_range))
            max_val = float(max(param_range))
            default_val = float(param_range[len(param_range)//2])  # Default to middle value
            step_val = float((max_val - min_val) / 100)
            
            custom_params[param_name] = st.slider(
                f"{param_name} ({description})",
                min_value=min_val,
                max_value=max_val,
                value=default_val,
                format="%f",
                step=step_val
            )
        elif param_type == 'int':
            custom_params[param_name] = st.slider(
                f"{param_name} ({description})",
                min_value=min(param_range),
                max_value=max(param_range),
                value=param_range[len(param_range)//2],  # Default to middle value
                step=1
            )
        elif param_type == 'int_none':
            # For int parameters that can be None
            use_none = st.checkbox(f"Use default for {param_name}", value=True)
            if use_none:
                custom_params[param_name] = None
            else:
                non_none_values = [v for v in param_range if v is not None]
                custom_params[param_name] = st.slider(
                    f"{param_name} ({description})",
                    min_value=min(non_none_values),
                    max_value=max(non_none_values),
                    value=non_none_values[len(non_none_values)//2],  # Default to middle value
                    step=1
                )
        elif param_type == 'categorical':
            custom_params[param_name] = st.selectbox(
                f"{param_name} ({description})",
                options=param_range,
                index=0
            )
        elif param_type == 'mixed':
            # For parameters that can be either string or numeric
            param_type = st.radio(
                f"Type for {param_name}",
                options=["Auto/Scale", "Custom Value"],
                horizontal=True
            )
            if param_type == "Auto/Scale":
                string_options = [opt for opt in param_range if isinstance(opt, str)]
                custom_params[param_name] = st.selectbox(f"{param_name} ({description})", options=string_options)
            else:
                numeric_options = [float(opt) for opt in param_range if isinstance(opt, (int, float))]
                min_val = float(min(numeric_options))
                max_val = float(max(numeric_options))
                default_val = float(numeric_options[len(numeric_options)//2])
                step_val = float((max_val - min_val) / 100)
                
                custom_params[param_name] = st.slider(
                    f"{param_name} ({description})",
                    min_value=min_val,
                    max_value=max_val,
                    value=default_val,
                    format="%f",
                    step=step_val
                )
        elif param_type == 'bool':
            custom_params[param_name] = st.checkbox(f"{param_name} ({description})", value=param_range[0])
    
    # Update model parameters
    for param, value in custom_params.items():
        if hasattr(model, param):
            setattr(model, param, value)

# Train model button
col1, col2 = st.columns([4, 1])
with col2:
    train_button = st.button("Train Model", type="primary")

# Initialize model evaluation info placeholder
evaluation_placeholder = st.empty()

# Train the model when button is clicked
if train_button:
    # Show loading spinner
    with st.spinner(f"Training {selected_model}..."):
        # Preprocess data
        X = df[selected_features].copy()
        y = df[target_column].copy()
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # Preprocess data
        X_train, y_train, feature_names, encoders = preprocess_data(
            pd.concat([X_train, y_train], axis=1),
            target_column=target_column,
            categorical_encoding=categorical_encoding,
            scaling=scaling
        )
        
        # Apply same preprocessing to test data without fitting
        X_test_encoded = X_test.copy()
        
        # Apply categorical encoding
        for col in X_test.select_dtypes(include=['object', 'category', 'bool']).columns:
            encoder_key = f'encoder_{col}'
            if encoder_key in encoders:
                # Handle unseen categories in test data by mapping to a default value
                try:
                    X_test_encoded[col] = encoders[encoder_key].transform(X_test[col])
                except ValueError:
                    # Find categories in test data that weren't in training data
                    unseen_categories = set(X_test[col].unique()) - set(encoders[encoder_key].classes_)
                    st.warning(f"Found unseen categories in test data for column '{col}': {unseen_categories}")
                    
                    # Map unseen categories to the most common category from training
                    X_test_filled = X_test[col].copy()
                    most_common_category = encoders[encoder_key].classes_[0]  # Use first class as default
                    
                    for unseen in unseen_categories:
                        X_test_filled = X_test_filled.replace(unseen, most_common_category)
                        
                    X_test_encoded[col] = encoders[encoder_key].transform(X_test_filled)
        
        # Apply scaling
        if scaling != 'none' and 'scaler' in encoders:
            num_cols = X_test.select_dtypes(include=['int64', 'float64']).columns.tolist()
            if num_cols:
                X_test_encoded[num_cols] = encoders['scaler'].transform(X_test[num_cols])
        
        # Convert test target to numeric for classification
        y_test_encoded = y_test.copy()
        if 'target_encoder' in encoders:
            try:
                y_test_encoded = encoders['target_encoder'].transform(y_test)
            except ValueError as e:
                # Handle unseen target categories
                st.warning(f"Found unseen target values in test data. Using hot-deck imputation: {str(e)}")
                
                # Use existing values from the encoder
                unique_values = set(y_test.unique())
                known_values = set(encoders['target_encoder'].classes_)
                unknown_values = unique_values - known_values
                
                if unknown_values:
                    # Create a mapping from unknown to known values
                    y_test_fixed = y_test.copy()
                    most_common = encoders['target_encoder'].classes_[0]  # Default to first class
                    
                    for unknown in unknown_values:
                        st.info(f"Replacing unknown target value '{unknown}' with '{most_common}'")
                        y_test_fixed = y_test_fixed.replace(unknown, most_common)
                    
                    y_test_encoded = encoders['target_encoder'].transform(y_test_fixed)
            
            y_train_encoded = y_train  # Already encoded during preprocessing
        else:
            y_train_encoded = y_train
        
        # Train and evaluate model
        start_time = time.time()
        
        if task_type == 'Classification':
            # Train and evaluate classification model
            results = evaluate_classification_model(model, X_train, X_test_encoded, y_train_encoded, y_test_encoded)
            
            # Compute learning curve
            train_sizes, train_scores, test_scores = compute_learning_curve(
                model, X_train, y_train_encoded, cv=5
            )
            
            results['learning_curve'] = {
                'train_sizes': train_sizes,
                'train_scores': train_scores,
                'test_scores': test_scores
            }
            
            # Store class names for classification
            if 'target_encoder' in encoders:
                results['class_names'] = encoders['target_encoder'].classes_.tolist()
            else:
                results['class_names'] = sorted(y.unique().tolist())
        else:
            # Train and evaluate regression model
            results = evaluate_regression_model(model, X_train, X_test_encoded, y_train_encoded, y_test_encoded)
            
            # Compute learning curve
            train_sizes, train_scores, test_scores = compute_learning_curve(
                model, X_train, y_train_encoded, cv=5
            )
            
            results['learning_curve'] = {
                'train_sizes': train_sizes,
                'train_scores': train_scores,
                'test_scores': test_scores
            }
        
        results['training_time'] = time.time() - start_time
        results['feature_names'] = feature_names
        
        # Save results to session state
        st.session_state.model_results[selected_model] = results
    
    # Success message
    st.success(f"Successfully trained {selected_model}!")

# Display evaluation results if available
if selected_model in st.session_state.model_results:
    results = st.session_state.model_results[selected_model]
    
    with evaluation_placeholder.container():
        st.subheader("Model Evaluation")
        
        # Display evaluation metrics
        col1, col2, col3 = st.columns(3)
        
        if task_type == 'Classification':
            with col1:
                st.metric("Accuracy", f"{results['accuracy']:.4f}")
            with col2:
                st.metric("Precision", f"{results['precision']:.4f}")
            with col3:
                st.metric("Recall", f"{results['recall']:.4f}")
            
            st.metric("F1 Score", f"{results['f1']:.4f}")
            
            if 'roc_auc' in results:
                st.metric("ROC AUC Score", f"{results['roc_auc']:.4f}")
        else:
            with col1:
                st.metric("RMSE", f"{results['rmse']:.4f}")
            with col2:
                st.metric("MAE", f"{results['mae']:.4f}")
            with col3:
                st.metric("R² Score", f"{results['r2']:.4f}")
        
        st.write(f"Training Time: {results['training_time']:.3f} seconds")
        
        # Learning curve
        if 'learning_curve' in results:
            st.subheader("Learning Curve")
            lc_fig = create_learning_curve_plot(
                results['learning_curve']['train_sizes'],
                results['learning_curve']['train_scores'],
                results['learning_curve']['test_scores'],
                title=f'Learning Curve - {selected_model}'
            )
            st.plotly_chart(lc_fig, use_container_width=True)
            
            st.info("The learning curve shows model performance as the training set size increases. A gap between training and cross-validation scores indicates overfitting, while both low scores indicate underfitting.")
        
        # Feature importance
        if results['feature_importances'] is not None:
            st.subheader("Feature Importance")
            fi_fig = create_feature_importance_plot(
                results['feature_importances'],
                results['feature_names'],
                selected_model
            )
            st.plotly_chart(fi_fig, use_container_width=True)
        
        # Classification-specific visualizations
        if task_type == 'Classification':
            # Confusion Matrix
            st.subheader("Confusion Matrix")
            cm_fig = create_confusion_matrix_plot(
                results['confusion_matrix'],
                results['class_names']
            )
            st.plotly_chart(cm_fig, use_container_width=True)
            
            # ROC Curve for binary classification
            if 'fpr' in results and 'tpr' in results:
                st.subheader("ROC Curve")
                roc_fig = create_roc_curve_plot(
                    results['fpr'],
                    results['tpr'],
                    results['roc_auc'],
                    selected_model
                )
                st.plotly_chart(roc_fig, use_container_width=True)
        else:
            # Regression-specific visualizations
            st.subheader("Residuals Plot")
            residuals_fig = create_residuals_plot(
                results['predictions']['y_true'],
                results['predictions']['y_pred']
            )
            st.plotly_chart(residuals_fig, use_container_width=True)
            
            # Actual vs Predicted
            st.subheader("Actual vs Predicted Values")
            pred_fig = px.scatter(
                x=results['predictions']['y_true'],
                y=results['predictions']['y_pred'],
                title='Actual vs Predicted Values',
                template='plotly_white',
                opacity=0.7,
                color_discrete_sequence=['#3366CC']
            )
            
            # Add diagonal line (perfect predictions)
            min_val = min(results['predictions']['y_true'].min(), results['predictions']['y_pred'].min())
            max_val = max(results['predictions']['y_true'].max(), results['predictions']['y_pred'].max())
            pred_fig.add_shape(
                type="line",
                x0=min_val,
                y0=min_val,
                x1=max_val,
                y1=max_val,
                line=dict(color="red", width=2, dash="dash"),
            )
            
            pred_fig.update_layout(
                xaxis_title='Actual Values',
                yaxis_title='Predicted Values',
                autosize=True,
                height=500,
            )
            
            st.plotly_chart(pred_fig, use_container_width=True)

# Comparison section if multiple models have been trained
if len(st.session_state.model_results) > 1:
    with st.expander("Model Comparison", expanded=True):
        st.subheader("Compare Models")
        
        # Create comparison dataframe
        comparison_data = []
        
        for model_name, results in st.session_state.model_results.items():
            if 'accuracy' in results:  # Classification
                comparison_data.append({
                    'Model': model_name,
                    'Accuracy': results['accuracy'],
                    'Precision': results['precision'],
                    'Recall': results['recall'],
                    'F1 Score': results['f1'],
                    'ROC AUC': results.get('roc_auc', None),
                    'Training Time (s)': results['training_time']
                })
            else:  # Regression
                comparison_data.append({
                    'Model': model_name,
                    'RMSE': results['rmse'],
                    'MAE': results['mae'],
                    'R² Score': results['r2'],
                    'Training Time (s)': results['training_time']
                })
        
        comparison_df = pd.DataFrame(comparison_data)
        st.dataframe(comparison_df, use_container_width=True)
        
        # Create comparison charts
        if 'Accuracy' in comparison_df.columns:  # Classification
            metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
            if not comparison_df['ROC AUC'].isna().all():
                metrics.append('ROC AUC')
        else:  # Regression
            metrics = ['R² Score']
            inverse_metrics = ['RMSE', 'MAE']
            
            # Add separate chart for error metrics (lower is better)
            error_df = comparison_df[['Model'] + inverse_metrics].melt(
                id_vars=['Model'], var_name='Metric', value_name='Value'
            )
            
            error_fig = px.bar(
                error_df,
                x='Model',
                y='Value',
                color='Metric',
                barmode='group',
                title='Error Metrics (lower is better)',
                template='plotly_white'
            )
            st.plotly_chart(error_fig, use_container_width=True)
        
        # Performance metrics chart (higher is better)
        perf_df = comparison_df[['Model'] + metrics].melt(
            id_vars=['Model'], var_name='Metric', value_name='Value'
        )
        
        perf_fig = px.bar(
            perf_df,
            x='Model',
            y='Value',
            color='Metric',
            barmode='group',
            title='Performance Metrics (higher is better)',
            template='plotly_white'
        )
        st.plotly_chart(perf_fig, use_container_width=True)
        
        # Training time comparison
        time_fig = px.bar(
            comparison_df,
            x='Model',
            y='Training Time (s)',
            title='Training Time Comparison',
            template='plotly_white',
            color='Training Time (s)'
        )
        st.plotly_chart(time_fig, use_container_width=True)

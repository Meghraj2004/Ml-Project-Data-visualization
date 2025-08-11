import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from utils.data_utils import preprocess_data
from utils.model_utils import (
    get_clustering_models, perform_clustering,
    get_model_hyperparameters, mine_association_rules
)
from utils.visualization_utils import (
    create_cluster_plot, create_pca_plot
)

# Set page configuration
st.set_page_config(
    page_title="Unsupervised Learning",
    page_icon="🧩",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🧩 Unsupervised Learning")

# Check if data is loaded
if 'data' not in st.session_state or st.session_state.data is None:
    st.warning("Please upload a dataset in the main page before exploring unsupervised learning.")
    st.stop()

# Get data from session state
df = st.session_state.data

# Sidebar for method selection
st.sidebar.header("Method Selection")
method = st.sidebar.radio(
    "Choose Unsupervised Learning Method",
    options=["Clustering", "Association Rules"]
)

# Main panel content based on selected method
if method == "Clustering":
    st.header("Clustering Analysis")
    
    # Feature selection for clustering
    st.sidebar.header("Feature Selection")
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    if len(numeric_cols) < 2:
        st.error("Clustering requires at least 2 numeric columns. Your dataset doesn't have enough numeric features.")
        st.stop()
    
    # Allow users to select features for clustering
    selected_features = st.sidebar.multiselect(
        "Select Features for Clustering",
        options=numeric_cols,
        default=numeric_cols[:min(5, len(numeric_cols))]
    )
    
    if len(selected_features) < 2:
        st.warning("Please select at least 2 features for clustering.")
        st.stop()
    
    # Data preprocessing options
    st.sidebar.header("Preprocessing")
    scale_data = st.sidebar.checkbox("Scale Features", value=True)
    
    # Model selection
    st.sidebar.header("Clustering Model")
    clustering_models = get_clustering_models()
    selected_model = st.sidebar.selectbox(
        "Select Clustering Algorithm",
        options=list(clustering_models.keys())
    )
    
    # Get the model instance
    model = clustering_models[selected_model]
    
    # Model hyperparameters
    model_params = get_model_hyperparameters(selected_model, model_type='clustering')
    
    st.sidebar.header("Hyperparameters")
    
    custom_params = {}
    for param_name, (param_range, description, param_type) in model_params.items():
        if param_name == 'n_clusters':  # Special handling for n_clusters
            n_clusters = st.sidebar.slider(
                f"{param_name} ({description})",
                min_value=min(param_range),
                max_value=max(param_range),
                value=3,
                step=1
            )
            custom_params[param_name] = n_clusters
        elif param_type == 'categorical':
            custom_params[param_name] = st.sidebar.selectbox(
                f"{param_name} ({description})",
                options=param_range,
                index=0
            )
        elif param_type == 'int':
            custom_params[param_name] = st.sidebar.slider(
                f"{param_name} ({description})",
                min_value=min(param_range),
                max_value=max(param_range),
                value=param_range[len(param_range)//2],
                step=1
            )
    
    # Update model parameters
    for param, value in custom_params.items():
        if hasattr(model, param):
            setattr(model, param, value)
    
    # Data preview
    with st.expander("Dataset Preview", expanded=False):
        st.dataframe(df[selected_features].head(10), use_container_width=True)
    
    # Perform clustering
    if st.button("Run Clustering Analysis", type="primary"):
        with st.spinner("Performing clustering analysis..."):
            # Preprocess data
            X = df[selected_features].copy()
            
            # Handle missing values
            for col in X.columns:
                if X[col].isnull().any():
                    X[col] = X[col].fillna(X[col].median())
            
            # Scale data if requested
            if scale_data:
                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(X)
                X_for_clustering = pd.DataFrame(X_scaled, columns=X.columns)
            else:
                X_for_clustering = X
            
            # Perform clustering
            clustering_results = perform_clustering(
                model, 
                X_for_clustering, 
                n_clusters=custom_params.get('n_clusters', 3)
            )
            
            # Store results
            labels = clustering_results['labels']
            silhouette = clustering_results['silhouette_score']
            n_clusters = clustering_results['n_clusters']
            
            # Display results
            st.success(f"Clustering completed with {n_clusters} clusters!")
            
            # Add cluster labels to the original data
            df_with_clusters = df.copy()
            df_with_clusters['Cluster'] = labels
            
            # Display metrics
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Number of Clusters", n_clusters)
            with col2:
                if silhouette is not None:
                    st.metric("Silhouette Score", f"{silhouette:.3f}")
                    st.info("Silhouette score ranges from -1 to 1. Values closer to 1 indicate better-defined clusters.")
                else:
                    st.warning("Silhouette score could not be calculated.")
            
            # Display cluster sizes
            cluster_counts = pd.DataFrame(df_with_clusters['Cluster'].value_counts().reset_index())
            cluster_counts.columns = ['Cluster', 'Count']
            cluster_counts['Percentage'] = cluster_counts['Count'] / len(df_with_clusters) * 100
            
            st.subheader("Cluster Sizes")
            col1, col2 = st.columns([2, 3])
            
            with col1:
                st.dataframe(cluster_counts, use_container_width=True)
            
            with col2:
                fig = px.pie(
                    cluster_counts, 
                    values='Count', 
                    names='Cluster',
                    title='Cluster Distribution',
                    color='Cluster',
                    color_discrete_sequence=px.colors.qualitative.Set1
                )
                st.plotly_chart(fig, use_container_width=True)
            
            # Visualize clusters
            st.subheader("Cluster Visualization")
            
            # Select features for visualization
            st.write("Select two features to visualize clusters:")
            col1, col2 = st.columns(2)
            with col1:
                x_feature = st.selectbox("X-axis Feature", options=selected_features, index=0)
            with col2:
                y_feature = st.selectbox("Y-axis Feature", options=selected_features, index=min(1, len(selected_features)-1))
            
            # Create cluster plot
            if x_feature != y_feature:
                cluster_plot = create_cluster_plot(
                    df, 
                    labels,
                    x_feature, 
                    y_feature,
                    title=f"Cluster Visualization: {x_feature} vs {y_feature}"
                )
                st.plotly_chart(cluster_plot, use_container_width=True)
            else:
                st.warning("Please select different features for x and y axes.")
            
            # PCA visualization for high-dimensional data
            if len(selected_features) > 2:
                st.subheader("PCA Visualization of Clusters")
                st.write("Principal Component Analysis (PCA) visualization of clusters in 2D:")
                
                # Create PCA plot colored by clusters
                if scale_data:
                    pca_data = pd.DataFrame(X_scaled, columns=selected_features)
                else:
                    pca_data = X.copy()
                
                pca_data['Cluster'] = labels
                pca = PCA(n_components=2)
                pca_result = pca.fit_transform(pca_data[selected_features])
                
                pca_df = pd.DataFrame(data=pca_result, columns=['PC1', 'PC2'])
                pca_df['Cluster'] = labels
                
                # Convert cluster labels to strings for consistent coloring
                pca_df['Cluster'] = 'Cluster ' + pca_df['Cluster'].astype(str)
                
                fig = px.scatter(
                    pca_df, 
                    x='PC1', 
                    y='PC2', 
                    color='Cluster',
                    title='PCA Cluster Visualization',
                    template='plotly_white',
                    opacity=0.7,
                )
                
                # Add variance explained annotation
                variance_explained = pca.explained_variance_ratio_
                fig.add_annotation(
                    text=f'Explained variance: PC1 {variance_explained[0]:.2%}, PC2 {variance_explained[1]:.2%}',
                    xref='paper', yref='paper',
                    x=0.5, y=1.05,
                    showarrow=False
                )
                
                st.plotly_chart(fig, use_container_width=True)
            
            # Cluster profile analysis
            st.subheader("Cluster Profiles")
            st.write("Analysis of feature distributions across clusters:")
            
            # Calculate cluster profiles
            cluster_profiles = df_with_clusters.groupby('Cluster')[selected_features].mean()
            
            # Show cluster profiles as table
            st.write("Average feature values by cluster:")
            st.dataframe(cluster_profiles, use_container_width=True)
            
            # Visualize cluster profiles
            profile_fig = px.line(
                cluster_profiles.reset_index().melt(
                    id_vars=['Cluster'],
                    value_vars=selected_features,
                    var_name='Feature',
                    value_name='Value'
                ),
                x='Feature',
                y='Value',
                color='Cluster',
                title='Feature Profiles by Cluster',
                markers=True
            )
            
            st.plotly_chart(profile_fig, use_container_width=True)
            
            # Radar chart for cluster comparison
            st.write("Radar chart comparison of clusters:")
            
            # Normalize feature values for radar chart
            scaler = StandardScaler()
            cluster_profiles_scaled = scaler.fit_transform(cluster_profiles)
            cluster_profiles_scaled = pd.DataFrame(
                cluster_profiles_scaled,
                index=cluster_profiles.index,
                columns=cluster_profiles.columns
            )
            
            # Create radar chart
            fig = go.Figure()
            
            for cluster in cluster_profiles_scaled.index:
                fig.add_trace(go.Scatterpolar(
                    r=cluster_profiles_scaled.loc[cluster].values.tolist() + [cluster_profiles_scaled.loc[cluster].values[0]],
                    theta=selected_features + [selected_features[0]],
                    fill='toself',
                    name=f'Cluster {cluster}'
                ))
            
            fig.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                    )
                ),
                title="Cluster Feature Comparison (Standardized)",
                showlegend=True
            )
            
            st.plotly_chart(fig, use_container_width=True)
            st.info("This radar chart shows standardized feature values for each cluster, making it easier to compare relative feature importance across clusters.")
            
            # Download cluster results
            st.subheader("Download Results")
            csv = df_with_clusters.to_csv(index=False)
            st.download_button(
                label="Download Data with Cluster Labels",
                data=csv,
                file_name="clustered_data.csv",
                mime="text/csv",
            )

else:  # Association Rules
    st.header("Association Rule Mining")
    
    # Explanation of association rules
    with st.expander("What are Association Rules?", expanded=False):
        st.markdown("""
        **Association rule mining** finds interesting relationships or patterns in large datasets. The most common application is market basket analysis, which finds relationships between items that customers buy together.

        **Key concepts:**
        - **Support**: The frequency of an itemset in the dataset.
        - **Confidence**: The likelihood that an item Y is purchased when item X is purchased.
        - **Lift**: The ratio of observed support to expected support if X and Y were independent.

        **Example**: If customers who buy bread also tend to buy butter, the rule would be "bread → butter".
        """)
    
    # Feature selection for association rules
    st.sidebar.header("Feature Selection")
    categorical_cols = df.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
    
    if len(categorical_cols) < 2:
        st.warning("Association rule mining works best with categorical features, but your dataset doesn't have many categorical columns.")
        # Allow using numeric columns by binning them
        st.sidebar.warning("Limited categorical features detected. You may want to convert numeric features to categorical by binning them.")
        
        # Option to include numeric features
        include_numeric = st.sidebar.checkbox("Include numeric features by binning", value=True)
        
        if include_numeric:
            numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
            
            for col in numeric_cols:
                if st.sidebar.checkbox(f"Include {col}", value=False):
                    n_bins = st.sidebar.slider(f"Number of bins for {col}", min_value=2, max_value=10, value=3)
                    
                    # Create binned version of column
                    df[f"{col}_binned"] = pd.cut(
                        df[col], 
                        bins=n_bins,
                        labels=[f"{col}_{i}" for i in range(1, n_bins+1)]
                    )
                    
                    categorical_cols.append(f"{col}_binned")
    
    # Allow users to select features for association rules
    selected_features = st.sidebar.multiselect(
        "Select Features for Association Rule Mining",
        options=categorical_cols,
        default=categorical_cols[:min(5, len(categorical_cols))]
    )
    
    if len(selected_features) < 2:
        st.warning("Please select at least 2 features for association rule mining.")
        st.stop()
    
    # Parameters for association rule mining
    st.sidebar.header("Rule Parameters")
    min_support = st.sidebar.slider(
        "Minimum Support",
        min_value=0.01,
        max_value=0.5,
        value=0.1,
        step=0.01,
        help="Minimum frequency threshold for itemsets"
    )
    
    min_confidence = st.sidebar.slider(
        "Minimum Confidence",
        min_value=0.1,
        max_value=1.0,
        value=0.5,
        step=0.05,
        help="Minimum threshold for rule confidence"
    )
    
    min_lift = st.sidebar.slider(
        "Minimum Lift",
        min_value=1.0,
        max_value=10.0,
        value=1.0,
        step=0.1,
        help="Minimum threshold for rule lift (1.0 means no correlation filter)"
    )
    
    # Data preview
    with st.expander("Dataset Preview", expanded=False):
        st.dataframe(df[selected_features].head(10), use_container_width=True)
    
    # Run association rule mining
    if st.button("Mine Association Rules", type="primary"):
        with st.spinner("Mining for association rules..."):
            # Prepare data
            df_selected = df[selected_features].copy()
            
            # Handle missing values
            for col in df_selected.columns:
                if df_selected[col].isnull().any():
                    df_selected[col] = df_selected[col].fillna("Unknown")
            
            # Mine association rules
            frequent_itemsets, rules = mine_association_rules(
                df_selected,
                min_support=min_support,
                min_confidence=min_confidence
            )
            
            # Display results
            if rules.empty:
                st.error("No rules found with the current parameters. Try lowering the minimum support or confidence.")
            else:
                # Filter rules by lift if specified
                if min_lift > 1.0:
                    rules = rules[rules['lift'] >= min_lift]
                
                if rules.empty:
                    st.error("No rules found with the current lift threshold. Try lowering the minimum lift.")
                else:
                    st.success(f"Found {len(rules)} association rules!")
                    
                    # Display frequent itemsets
                    st.subheader("Frequent Itemsets")
                    st.write(f"Number of frequent itemsets: {len(frequent_itemsets)}")
                    
                    # Format the itemsets for better display
                    frequent_itemsets['itemsets_str'] = frequent_itemsets['itemsets'].apply(lambda x: ', '.join(sorted(list(x))))
                    frequent_itemsets_display = frequent_itemsets[['itemsets_str', 'support']]
                    frequent_itemsets_display.columns = ['Items', 'Support']
                    frequent_itemsets_display = frequent_itemsets_display.sort_values('Support', ascending=False)
                    
                    st.dataframe(frequent_itemsets_display.head(20), use_container_width=True)
                    
                    # Display top rules
                    st.subheader("Top Association Rules")
                    
                    # Format the rules for better display
                    rules['antecedents_str'] = rules['antecedents'].apply(lambda x: ', '.join(sorted(list(x))))
                    rules['consequents_str'] = rules['consequents'].apply(lambda x: ', '.join(sorted(list(x))))
                    rules_display = rules[['antecedents_str', 'consequents_str', 'support', 'confidence', 'lift']]
                    rules_display.columns = ['Antecedents', 'Consequents', 'Support', 'Confidence', 'Lift']
                    rules_display = rules_display.sort_values('Lift', ascending=False)
                    
                    st.dataframe(rules_display, use_container_width=True)
                    
                    # Visualize top rules
                    st.subheader("Rule Visualization")
                    
                    # Scatter plot of rules
                    top_rules = rules_display.head(50)  # Limit to top 50 rules for visualization
                    
                    fig = px.scatter(
                        top_rules, 
                        x='Support', 
                        y='Confidence', 
                        size='Lift',
                        color='Lift',
                        hover_name=top_rules.index,
                        hover_data=['Antecedents', 'Consequents', 'Support', 'Confidence', 'Lift'],
                        title='Association Rules (Support vs Confidence, sized by Lift)',
                        color_continuous_scale='Viridis',
                    )
                    
                    fig.update_layout(
                        xaxis_title='Support',
                        yaxis_title='Confidence',
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Network visualization of top rules
                    st.subheader("Network Visualization of Top Rules")
                    st.write("Showing connections between items based on the top association rules:")
                    
                    # Prepare data for network visualization
                    top_n_rules = min(15, len(rules_display))  # Limit to top 15 rules for network clarity
                    top_rules = rules_display.head(top_n_rules)
                    
                    # Create network graph
                    network_fig = go.Figure()
                    
                    # Track unique nodes and edges
                    nodes = set()
                    edges = []
                    
                    # Add nodes and edges from rules
                    for idx, rule in top_rules.iterrows():
                        antecedents = rule['Antecedents'].split(', ')
                        consequents = rule['Consequents'].split(', ')
                        
                        for ant in antecedents:
                            nodes.add(ant)
                            for cons in consequents:
                                nodes.add(cons)
                                edges.append((ant, cons, rule['Lift']))
                    
                    # Create node positions (simple circle layout)
                    import math
                    node_list = list(nodes)
                    node_positions = {}
                    n = len(node_list)
                    radius = 1
                    
                    for i, node in enumerate(node_list):
                        angle = 2 * math.pi * i / n
                        node_positions[node] = (radius * math.cos(angle), radius * math.sin(angle))
                    
                    # Add edges
                    for source, target, weight in edges:
                        network_fig.add_trace(go.Scatter(
                            x=[node_positions[source][0], node_positions[target][0]],
                            y=[node_positions[source][1], node_positions[target][1]],
                            mode='lines',
                            line=dict(width=weight, color='rgba(100,100,100,0.5)'),
                            hoverinfo='none'
                        ))
                    
                    # Add nodes
                    network_fig.add_trace(go.Scatter(
                        x=[pos[0] for pos in node_positions.values()],
                        y=[pos[1] for pos in node_positions.values()],
                        mode='markers+text',
                        marker=dict(size=15, color='lightblue', line=dict(width=1, color='black')),
                        text=list(node_positions.keys()),
                        textposition='top center',
                        hoverinfo='text'
                    ))
                    
                    network_fig.update_layout(
                        title='Association Rule Network',
                        showlegend=False,
                        hovermode='closest',
                        margin=dict(b=20, l=5, r=5, t=40),
                        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)
                    )
                    
                    st.plotly_chart(network_fig, use_container_width=True)
                    
                    # Download results
                    st.subheader("Download Results")
                    
                    csv_rules = rules_display.to_csv(index=False)
                    st.download_button(
                        label="Download Association Rules",
                        data=csv_rules,
                        file_name="association_rules.csv",
                        mime="text/csv",
                    )
                    
                    csv_itemsets = frequent_itemsets_display.to_csv(index=False)
                    st.download_button(
                        label="Download Frequent Itemsets",
                        data=csv_itemsets,
                        file_name="frequent_itemsets.csv",
                        mime="text/csv",
                    )

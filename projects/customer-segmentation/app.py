import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Set page config
st.set_page_config(
    page_title="Customer Segmentation Analysis",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main > div {
        padding-top: 2rem;
    }
    .stMetric {
        background-color: #f0f2f6;
        padding: 10px;
        border-radius: 10px;
        border-left: 4px solid #667eea;
    }
    .plot-container {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# Title and description
st.title("🎯 Customer Segmentation Analysis")
st.markdown("---")
st.markdown("""
This application performs customer segmentation using K-Means clustering to identify distinct customer groups 
based on their purchasing behavior, demographics, and engagement patterns.
""")

# Sidebar for controls
st.sidebar.header("📊 Analysis Controls")

# Generate sample data
@st.cache_data
def generate_sample_data():
    np.random.seed(42)
    n_customers = 1000
    
    # Generate synthetic customer data
    data = {
        'customer_id': range(1, n_customers + 1),
        'age': np.random.normal(40, 15, n_customers).astype(int),
        'annual_income': np.random.normal(50000, 20000, n_customers),
        'spending_score': np.random.randint(1, 101, n_customers),
        'frequency': np.random.poisson(25, n_customers),
        'recency': np.random.exponential(30, n_customers),
        'monetary': np.random.exponential(500, n_customers),
        'tenure_months': np.random.randint(1, 61, n_customers),
        'num_purchases': np.random.poisson(15, n_customers),
        'avg_order_value': np.random.normal(150, 50, n_customers)
    }
    
    # Ensure realistic ranges
    data['age'] = np.clip(data['age'], 18, 80)
    data['annual_income'] = np.clip(data['annual_income'], 20000, 150000)
    data['recency'] = np.clip(data['recency'], 1, 365)
    data['monetary'] = np.clip(data['monetary'], 10, 5000)
    data['avg_order_value'] = np.clip(data['avg_order_value'], 20, 500)
    
    return pd.DataFrame(data)

# Load data
df = generate_sample_data()

# Sidebar controls
st.sidebar.subheader("Clustering Parameters")
n_clusters = st.sidebar.slider("Number of Clusters", 2, 8, 4)
features_to_use = st.sidebar.multiselect(
    "Select Features for Clustering",
    ['age', 'annual_income', 'spending_score', 'frequency', 'recency', 'monetary', 'tenure_months', 'num_purchases', 'avg_order_value'],
    default=['annual_income', 'spending_score', 'frequency', 'monetary']
)

# Main content
if len(features_to_use) < 2:
    st.error("Please select at least 2 features for clustering.")
else:
    # Prepare data for clustering
    X = df[features_to_use]
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Perform K-Means clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)
    
    # Add cluster labels to dataframe
    df['cluster'] = clusters
    
    # Display metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Customers", len(df))
    
    with col2:
        st.metric("Number of Clusters", n_clusters)
    
    with col3:
        st.metric("Features Used", len(features_to_use))
    
    with col4:
        inertia = kmeans.inertia_
        st.metric("Inertia", f"{inertia:.2f}")
    
    # Tabs for different views
    tab1, tab2, tab3, tab4 = st.tabs(["🔍 Cluster Analysis", "📊 Visualizations", "📈 Cluster Profiles", "📋 Data Explorer"])
    
    with tab1:
        st.header("Cluster Analysis Results")
        
        # Elbow method
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Elbow Method")
            K_range = range(1, 11)
            inertias = []
            
            for k in K_range:
                kmeans_temp = KMeans(n_clusters=k, random_state=42, n_init=10)
                kmeans_temp.fit(X_scaled)
                inertias.append(kmeans_temp.inertia_)
            
            fig_elbow = go.Figure()
            fig_elbow.add_trace(go.Scatter(
                x=list(K_range),
                y=inertias,
                mode='lines+markers',
                line=dict(color='#667eea', width=3),
                marker=dict(size=8)
            ))
            fig_elbow.update_layout(
                title="Elbow Method for Optimal K",
                xaxis_title="Number of Clusters (K)",
                yaxis_title="Inertia",
                template="plotly_white"
            )
            st.plotly_chart(fig_elbow, use_container_width=True)
        
        with col2:
            st.subheader("Cluster Sizes")
            cluster_sizes = df['cluster'].value_counts().sort_index()
            
            fig_sizes = go.Figure(data=[
                go.Bar(
                    x=[f"Cluster {i}" for i in cluster_sizes.index],
                    y=cluster_sizes.values,
                    marker_color='#667eea'
                )
            ])
            fig_sizes.update_layout(
                title="Number of Customers per Cluster",
                xaxis_title="Cluster",
                yaxis_title="Number of Customers",
                template="plotly_white"
            )
            st.plotly_chart(fig_sizes, use_container_width=True)
    
    with tab2:
        st.header("Cluster Visualizations")
        
        # PCA for 2D visualization
        if len(features_to_use) > 2:
            pca = PCA(n_components=2)
            X_pca = pca.fit_transform(X_scaled)
            
            fig_pca = px.scatter(
                x=X_pca[:, 0], 
                y=X_pca[:, 1], 
                color=clusters,
                color_continuous_scale='viridis',
                title="Customer Clusters (PCA Visualization)",
                labels={'x': f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)', 
                       'y': f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)'}
            )
            fig_pca.update_layout(template="plotly_white")
            st.plotly_chart(fig_pca, use_container_width=True)
        
        # Feature pairplot
        if len(features_to_use) >= 2:
            st.subheader("Feature Relationships by Cluster")
            
            # Select two features for scatter plot
            col1, col2 = st.columns(2)
            with col1:
                feature_x = st.selectbox("X-axis Feature", features_to_use, index=0)
            with col2:
                feature_y = st.selectbox("Y-axis Feature", features_to_use, index=1)
            
            fig_scatter = px.scatter(
                df, 
                x=feature_x, 
                y=feature_y, 
                color='cluster',
                color_continuous_scale='viridis',
                title=f"{feature_x} vs {feature_y} by Cluster",
                hover_data=['customer_id']
            )
            fig_scatter.update_layout(template="plotly_white")
            st.plotly_chart(fig_scatter, use_container_width=True)
    
    with tab3:
        st.header("Cluster Profiles")
        
        # Calculate cluster profiles
        cluster_profiles = df.groupby('cluster')[features_to_use].agg(['mean', 'std']).round(2)
        
        for cluster_id in range(n_clusters):
            st.subheader(f"Cluster {cluster_id}")
            
            cluster_data = df[df['cluster'] == cluster_id]
            cluster_size = len(cluster_data)
            
            col1, col2 = st.columns([1, 3])
            
            with col1:
                st.metric("Size", cluster_size)
                st.metric("Percentage", f"{cluster_size/len(df)*100:.1f}%")
            
            with col2:
                # Feature means for this cluster
                means = cluster_data[features_to_use].mean()
                
                fig_profile = go.Figure()
                fig_profile.add_trace(go.Bar(
                    x=features_to_use,
                    y=means.values,
                    marker_color='#667eea'
                ))
                fig_profile.update_layout(
                    title=f"Average Feature Values - Cluster {cluster_id}",
                    xaxis_title="Features",
                    yaxis_title="Average Value",
                    template="plotly_white"
                )
                st.plotly_chart(fig_profile, use_container_width=True)
            
            # Cluster characteristics
            characteristics = []
            for feature in features_to_use:
                mean_val = cluster_data[feature].mean()
                overall_mean = df[feature].mean()
                if mean_val > overall_mean * 1.1:
                    characteristics.append(f"High {feature}")
                elif mean_val < overall_mean * 0.9:
                    characteristics.append(f"Low {feature}")
            
            if characteristics:
                st.write("**Key Characteristics:**", ", ".join(characteristics))
            
            st.markdown("---")
    
    with tab4:
        st.header("Data Explorer")
        
        # Filter options
        col1, col2 = st.columns(2)
        with col1:
            selected_cluster = st.selectbox("Filter by Cluster", ["All"] + [f"Cluster {i}" for i in range(n_clusters)])
        with col2:
            show_rows = st.number_input("Number of rows to show", 10, 100, 20)
        
        # Filter data
        if selected_cluster != "All":
            cluster_num = int(selected_cluster.split()[1])
            filtered_df = df[df['cluster'] == cluster_num]
        else:
            filtered_df = df
        
        # Display data
        st.dataframe(filtered_df.head(show_rows), use_container_width=True)
        
        # Download button
        csv = filtered_df.to_csv(index=False)
        st.download_button(
            label="Download Data as CSV",
            data=csv,
            file_name="customer_segmentation_results.csv",
            mime="text/csv"
        )

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>Customer Segmentation Analysis | Built with Streamlit & Scikit-learn</p>
</div>
""", unsafe_allow_html=True)
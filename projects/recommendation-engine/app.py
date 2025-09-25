import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import plotly.express as px
import plotly.graph_objects as go
from collections import defaultdict
import random

# Set page config
st.set_page_config(
    page_title="E-commerce Recommendation Engine",
    page_icon="🛍️",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main > div {
        padding-top: 2rem;
    }
    .product-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 10px 0;
        border-left: 4px solid #667eea;
    }
    .recommendation-card {
        background-color: #f8f9fa;
        padding: 15px;
        border-radius: 8px;
        margin: 10px 0;
        border-left: 3px solid #28a745;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.title("🛍️ E-commerce Recommendation Engine")
st.markdown("---")
st.markdown("Advanced recommendation system using collaborative filtering and content-based filtering")

# Generate sample data
@st.cache_data
def generate_sample_data():
    # Product data
    products = {
        'product_id': range(1, 101),
        'name': [f'Product {i}' for i in range(1, 101)],
        'category': np.random.choice(['Electronics', 'Clothing', 'Books', 'Home', 'Sports'], 100),
        'price': np.random.uniform(10, 500, 100),
        'rating': np.random.uniform(3.0, 5.0, 100),
        'description': [f'Description for product {i}' for i in range(1, 101)],
        'brand': np.random.choice(['Brand A', 'Brand B', 'Brand C', 'Brand D', 'Brand E'], 100)
    }
    
    # User data
    users = {
        'user_id': range(1, 201),
        'age': np.random.randint(18, 65, 200),
        'gender': np.random.choice(['M', 'F'], 200),
        'location': np.random.choice(['NYC', 'LA', 'Chicago', 'Miami', 'Seattle'], 200)
    }
    
    # Purchase history
    purchases = []
    for user_id in range(1, 201):
        num_purchases = np.random.randint(1, 20)
        user_products = np.random.choice(range(1, 101), num_purchases, replace=False)
        for product_id in user_products:
            purchases.append({
                'user_id': user_id,
                'product_id': product_id,
                'rating': np.random.randint(1, 6),
                'purchase_date': pd.date_range('2023-01-01', periods=1)[0] + pd.Timedelta(days=np.random.randint(0, 365))
            })
    
    return pd.DataFrame(products), pd.DataFrame(users), pd.DataFrame(purchases)

# Load data
products_df, users_df, purchases_df = generate_sample_data()

# Sidebar
st.sidebar.header("🎯 Recommendation Settings")

# User selection
user_id = st.sidebar.selectbox("Select User ID", range(1, 201))
recommendation_type = st.sidebar.selectbox(
    "Recommendation Type",
    ["Collaborative Filtering", "Content-Based", "Hybrid"]
)
num_recommendations = st.sidebar.slider("Number of Recommendations", 1, 10, 5)

# Main content
tab1, tab2, tab3, tab4 = st.tabs(["👤 User Profile", "🎯 Recommendations", "📊 Analytics", "📈 Performance"])

with tab1:
    st.header("User Profile & History")
    
    # User info
    user_info = users_df[users_df['user_id'] == user_id].iloc[0]
    user_purchases = purchases_df[purchases_df['user_id'] == user_id]
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("User ID", user_id)
    with col2:
        st.metric("Age", user_info['age'])
    with col3:
        st.metric("Total Purchases", len(user_purchases))
    
    # Purchase history
    st.subheader("Purchase History")
    if not user_purchases.empty:
        history_with_products = user_purchases.merge(products_df, on='product_id')
        
        for _, purchase in history_with_products.iterrows():
            st.markdown(f"""
            <div class="product-card">
                <h4>{purchase['name']}</h4>
                <p><strong>Category:</strong> {purchase['category']} | <strong>Price:</strong> ${purchase['price']:.2f}</p>
                <p><strong>Rating Given:</strong> {purchase['rating']}/5 | <strong>Purchase Date:</strong> {purchase['purchase_date'].strftime('%Y-%m-%d')}</p>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No purchase history available for this user.")
    
    # User preferences analysis
    if not user_purchases.empty:
        st.subheader("User Preferences")
        
        history_with_products = user_purchases.merge(products_df, on='product_id')
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Category preferences
            category_counts = history_with_products['category'].value_counts()
            fig_cat = px.pie(
                values=category_counts.values,
                names=category_counts.index,
                title="Category Preferences"
            )
            st.plotly_chart(fig_cat, use_container_width=True)
        
        with col2:
            # Price range preferences
            fig_price = px.histogram(
                history_with_products,
                x='price',
                title="Price Range Preferences",
                nbins=10
            )
            st.plotly_chart(fig_price, use_container_width=True)

with tab2:
    st.header("Personalized Recommendations")
    
    # Collaborative Filtering
    def collaborative_filtering(user_id, num_recommendations=5):
        # Create user-item matrix
        user_item_matrix = purchases_df.pivot_table(
            index='user_id',
            columns='product_id',
            values='rating',
            fill_value=0
        )
        
        # Calculate user similarity
        user_similarity = cosine_similarity(user_item_matrix)
        user_similarity_df = pd.DataFrame(
            user_similarity,
            index=user_item_matrix.index,
            columns=user_item_matrix.index
        )
        
        # Get similar users
        similar_users = user_similarity_df[user_id].sort_values(ascending=False)[1:6]
        
        # Get recommendations from similar users
        user_purchases = purchases_df[purchases_df['user_id'] == user_id]['product_id'].tolist()
        recommendations = []
        
        for similar_user_id in similar_users.index:
            similar_user_purchases = purchases_df[
                (purchases_df['user_id'] == similar_user_id) & 
                (~purchases_df['product_id'].isin(user_purchases))
            ]
            
            for _, purchase in similar_user_purchases.iterrows():
                recommendations.append({
                    'product_id': purchase['product_id'],
                    'score': similar_users[similar_user_id] * purchase['rating']
                })
        
        # Aggregate and sort recommendations
        rec_scores = defaultdict(float)
        for rec in recommendations:
            rec_scores[rec['product_id']] += rec['score']
        
        top_recommendations = sorted(rec_scores.items(), key=lambda x: x[1], reverse=True)
        return [prod_id for prod_id, _ in top_recommendations[:num_recommendations]]
    
    # Content-Based Filtering
    def content_based_filtering(user_id, num_recommendations=5):
        # Get user's purchase history
        user_purchases = purchases_df[purchases_df['user_id'] == user_id]
        
        if user_purchases.empty:
            return random.sample(range(1, 101), num_recommendations)
        
        # Get purchased products
        purchased_products = user_purchases.merge(products_df, on='product_id')
        
        # Create content profile
        user_categories = purchased_products['category'].value_counts()
        preferred_category = user_categories.index[0] if not user_categories.empty else 'Electronics'
        
        # Find similar products
        similar_products = products_df[
            (products_df['category'] == preferred_category) & 
            (~products_df['product_id'].isin(user_purchases['product_id']))
        ]
        
        # Sort by rating
        similar_products = similar_products.sort_values('rating', ascending=False)
        
        return similar_products['product_id'].head(num_recommendations).tolist()
    
    # Hybrid Filtering
    def hybrid_filtering(user_id, num_recommendations=5):
        collab_recs = collaborative_filtering(user_id, num_recommendations)
        content_recs = content_based_filtering(user_id, num_recommendations)
        
        # Combine recommendations
        hybrid_recs = list(set(collab_recs + content_recs))
        return hybrid_recs[:num_recommendations]
    
    # Get recommendations based on selected type
    if recommendation_type == "Collaborative Filtering":
        recommended_products = collaborative_filtering(user_id, num_recommendations)
    elif recommendation_type == "Content-Based":
        recommended_products = content_based_filtering(user_id, num_recommendations)
    else:  # Hybrid
        recommended_products = hybrid_filtering(user_id, num_recommendations)
    
    # Display recommendations
    st.subheader(f"{recommendation_type} Recommendations")
    
    if recommended_products:
        for product_id in recommended_products:
            product = products_df[products_df['product_id'] == product_id].iloc[0]
            
            # Calculate recommendation score (simulated)
            score = random.uniform(0.7, 0.95)
            
            st.markdown(f"""
            <div class="recommendation-card">
                <h4>📦 {product['name']}</h4>
                <p><strong>Category:</strong> {product['category']} | <strong>Brand:</strong> {product['brand']}</p>
                <p><strong>Price:</strong> ${product['price']:.2f} | <strong>Rating:</strong> {product['rating']:.1f}/5</p>
                <p><strong>Recommendation Score:</strong> {score:.2f}</p>
                <p><strong>Description:</strong> {product['description']}</p>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No recommendations available for this user.")

with tab3:
    st.header("Recommendation Analytics")
    
    # Overall statistics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Products", len(products_df))
    with col2:
        st.metric("Total Users", len(users_df))
    with col3:
        st.metric("Total Purchases", len(purchases_df))
    with col4:
        avg_rating = purchases_df['rating'].mean()
        st.metric("Average Rating", f"{avg_rating:.2f}")
    
    # Product popularity
    st.subheader("Product Popularity")
    
    product_popularity = purchases_df.groupby('product_id').size().reset_index(name='purchase_count')
    product_popularity = product_popularity.merge(products_df, on='product_id')
    product_popularity = product_popularity.sort_values('purchase_count', ascending=False)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Top products by purchases
        top_products = product_popularity.head(10)
        fig_pop = px.bar(
            top_products,
            x='purchase_count',
            y='name',
            orientation='h',
            title="Top 10 Most Popular Products"
        )
        st.plotly_chart(fig_pop, use_container_width=True)
    
    with col2:
        # Category distribution
        category_dist = purchases_df.merge(products_df, on='product_id')['category'].value_counts()
        fig_cat = px.pie(
            values=category_dist.values,
            names=category_dist.index,
            title="Purchases by Category"
        )
        st.plotly_chart(fig_cat, use_container_width=True)
    
    # Rating distribution
    st.subheader("Rating Distribution")
    
    fig_rating = px.histogram(
        purchases_df,
        x='rating',
        title="Distribution of User Ratings",
        nbins=5
    )
    st.plotly_chart(fig_rating, use_container_width=True)
    
    # User behavior analysis
    st.subheader("User Behavior Analysis")
    
    user_stats = purchases_df.groupby('user_id').agg({
        'product_id': 'count',
        'rating': 'mean'
    }).reset_index()
    user_stats.columns = ['user_id', 'total_purchases', 'avg_rating']
    
    fig_behavior = px.scatter(
        user_stats,
        x='total_purchases',
        y='avg_rating',
        title="User Purchase Behavior",
        labels={'total_purchases': 'Total Purchases', 'avg_rating': 'Average Rating Given'}
    )
    st.plotly_chart(fig_behavior, use_container_width=True)

with tab4:
    st.header("Recommendation Performance")
    
    # Simulate performance metrics
    st.subheader("Performance Metrics")
    
    # Simulated metrics for different algorithms
    metrics_data = {
        'Algorithm': ['Collaborative Filtering', 'Content-Based', 'Hybrid'],
        'Precision': [0.65, 0.58, 0.72],
        'Recall': [0.42, 0.38, 0.46],
        'F1-Score': [0.51, 0.46, 0.56],
        'Coverage': [0.35, 0.42, 0.48]
    }
    
    metrics_df = pd.DataFrame(metrics_data)
    
    # Display metrics table
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)
    
    # Visualize performance comparison
    col1, col2 = st.columns(2)
    
    with col1:
        fig_metrics = px.bar(
            metrics_df,
            x='Algorithm',
            y='Precision',
            title="Precision Comparison"
        )
        st.plotly_chart(fig_metrics, use_container_width=True)
    
    with col2:
        fig_f1 = px.bar(
            metrics_df,
            x='Algorithm',
            y='F1-Score',
            title="F1-Score Comparison"
        )
        st.plotly_chart(fig_f1, use_container_width=True)
    
    # A/B Test Results
    st.subheader("A/B Test Results")
    
    ab_test_data = {
        'Metric': ['Click-through Rate', 'Conversion Rate', 'Average Order Value', 'User Satisfaction'],
        'Control Group': [0.12, 0.08, 45.30, 3.2],
        'Recommendation Group': [0.18, 0.12, 52.80, 4.1],
        'Improvement': ['+50%', '+50%', '+16.6%', '+28.1%']
    }
    
    ab_test_df = pd.DataFrame(ab_test_data)
    st.dataframe(ab_test_df, use_container_width=True, hide_index=True)
    
    # ROI Analysis
    st.subheader("ROI Analysis")
    
    roi_data = {
        'Month': ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun'],
        'Revenue Increase': [1200, 1800, 2300, 2900, 3400, 4100],
        'Implementation Cost': [500, 200, 200, 200, 200, 200]
    }
    
    roi_df = pd.DataFrame(roi_data)
    roi_df['Net Benefit'] = roi_df['Revenue Increase'] - roi_df['Implementation Cost']
    roi_df['ROI'] = (roi_df['Net Benefit'] / roi_df['Implementation Cost']) * 100
    
    fig_roi = px.line(
        roi_df,
        x='Month',
        y='ROI',
        title="ROI Over Time (%)",
        markers=True
    )
    st.plotly_chart(fig_roi, use_container_width=True)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>E-commerce Recommendation Engine | Built with Streamlit & Scikit-learn</p>
</div>
""", unsafe_allow_html=True)
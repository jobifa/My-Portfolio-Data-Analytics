import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(
    page_title="Predictive Analytics Dashboard",
    page_icon="📈",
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
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
        margin: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Title and description
st.title("📈 Predictive Analytics Dashboard")
st.markdown("---")
st.markdown("""
This dashboard provides sales forecasting using machine learning models to predict future trends and performance.
Analyze historical data and generate accurate predictions for business planning.
""")

# Sidebar for controls
st.sidebar.header("🔧 Dashboard Controls")

# Generate sample sales data
@st.cache_data
def generate_sales_data():
    np.random.seed(42)
    
    # Generate 2 years of daily sales data
    dates = pd.date_range(start='2022-01-01', end='2023-12-31', freq='D')
    n_days = len(dates)
    
    # Create seasonal trends
    seasonal_component = 100 * np.sin(2 * np.pi * np.arange(n_days) / 365.25)
    trend_component = 0.1 * np.arange(n_days)
    
    # Add weekly patterns (higher sales on weekends)
    weekly_pattern = []
    for date in dates:
        if date.weekday() >= 5:  # Weekend
            weekly_pattern.append(50)
        else:  # Weekday
            weekly_pattern.append(0)
    
    # Random noise
    noise = np.random.normal(0, 30, n_days)
    
    # Combine components
    base_sales = 1000 + seasonal_component + trend_component + weekly_pattern + noise
    
    # Create additional features
    data = {
        'date': dates,
        'sales': np.clip(base_sales, 100, None),
        'marketing_spend': np.random.normal(500, 100, n_days),
        'temperature': 20 + 15 * np.sin(2 * np.pi * np.arange(n_days) / 365.25) + np.random.normal(0, 5, n_days),
        'promotion': np.random.choice([0, 1], n_days, p=[0.8, 0.2]),
        'competitor_price': np.random.normal(50, 10, n_days),
        'website_visits': np.random.poisson(1000, n_days),
    }
    
    df = pd.DataFrame(data)
    
    # Add derived features
    df['day_of_week'] = df['date'].dt.dayofweek
    df['month'] = df['date'].dt.month
    df['quarter'] = df['date'].dt.quarter
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
    
    return df

# Load data
df = generate_sales_data()

# Sidebar controls
st.sidebar.subheader("Time Range")
start_date = st.sidebar.date_input("Start Date", df['date'].min())
end_date = st.sidebar.date_input("End Date", df['date'].max())

st.sidebar.subheader("Prediction Settings")
model_type = st.sidebar.selectbox("Model Type", ["Linear Regression", "Random Forest"])
forecast_days = st.sidebar.slider("Forecast Days", 7, 90, 30)

# Filter data by date range
mask = (df['date'] >= pd.Timestamp(start_date)) & (df['date'] <= pd.Timestamp(end_date))
filtered_df = df[mask].copy()

# Main dashboard
tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "🔮 Predictions", "📈 Analytics", "🎯 Performance"])

with tab1:
    st.header("Sales Overview")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_sales = filtered_df['sales'].sum()
        st.metric("Total Sales", f"${total_sales:,.0f}")
    
    with col2:
        avg_daily_sales = filtered_df['sales'].mean()
        st.metric("Avg Daily Sales", f"${avg_daily_sales:,.0f}")
    
    with col3:
        max_sales = filtered_df['sales'].max()
        st.metric("Peak Sales Day", f"${max_sales:,.0f}")
    
    with col4:
        growth_rate = ((filtered_df['sales'].iloc[-30:].mean() - filtered_df['sales'].iloc[:30].mean()) / filtered_df['sales'].iloc[:30].mean()) * 100
        st.metric("Growth Rate", f"{growth_rate:.1f}%")
    
    # Sales trend chart
    st.subheader("Sales Trend")
    
    fig_trend = go.Figure()
    fig_trend.add_trace(go.Scatter(
        x=filtered_df['date'],
        y=filtered_df['sales'],
        mode='lines',
        name='Daily Sales',
        line=dict(color='#667eea', width=2)
    ))
    
    # Add moving average
    ma_7 = filtered_df['sales'].rolling(window=7).mean()
    fig_trend.add_trace(go.Scatter(
        x=filtered_df['date'],
        y=ma_7,
        mode='lines',
        name='7-Day Moving Average',
        line=dict(color='#ff6b6b', width=2, dash='dash')
    ))
    
    fig_trend.update_layout(
        title="Sales Trend Over Time",
        xaxis_title="Date",
        yaxis_title="Sales ($)",
        template="plotly_white",
        height=500
    )
    st.plotly_chart(fig_trend, use_container_width=True)
    
    # Sales distribution
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Sales Distribution")
        fig_hist = px.histogram(
            filtered_df, 
            x='sales', 
            nbins=30,
            title="Sales Distribution",
            color_discrete_sequence=['#667eea']
        )
        fig_hist.update_layout(template="plotly_white")
        st.plotly_chart(fig_hist, use_container_width=True)
    
    with col2:
        st.subheader("Sales by Day of Week")
        daily_sales = filtered_df.groupby('day_of_week')['sales'].mean().reset_index()
        days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        daily_sales['day_name'] = [days[i] for i in daily_sales['day_of_week']]
        
        fig_daily = px.bar(
            daily_sales, 
            x='day_name', 
            y='sales',
            title="Average Sales by Day of Week",
            color_discrete_sequence=['#667eea']
        )
        fig_daily.update_layout(template="plotly_white")
        st.plotly_chart(fig_daily, use_container_width=True)

with tab2:
    st.header("Sales Predictions")
    
    # Prepare data for modeling
    feature_columns = ['marketing_spend', 'temperature', 'promotion', 'competitor_price', 
                      'website_visits', 'day_of_week', 'month', 'quarter', 'is_weekend']
    
    X = filtered_df[feature_columns]
    y = filtered_df['sales']
    
    # Split data (80% training, 20% testing)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    # Train model
    if model_type == "Linear Regression":
        model = LinearRegression()
    else:
        model = RandomForestRegressor(n_estimators=100, random_state=42)
    
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Model performance metrics
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("MAE", f"${mae:.2f}")
    with col2:
        st.metric("RMSE", f"${rmse:.2f}")
    with col3:
        st.metric("R² Score", f"{r2:.3f}")
    
    # Actual vs Predicted chart
    st.subheader("Actual vs Predicted Sales")
    
    test_dates = filtered_df['date'][split_idx:]
    
    fig_pred = go.Figure()
    fig_pred.add_trace(go.Scatter(
        x=test_dates,
        y=y_test,
        mode='lines+markers',
        name='Actual Sales',
        line=dict(color='#667eea', width=2)
    ))
    fig_pred.add_trace(go.Scatter(
        x=test_dates,
        y=y_pred,
        mode='lines+markers',
        name='Predicted Sales',
        line=dict(color='#ff6b6b', width=2, dash='dash')
    ))
    
    fig_pred.update_layout(
        title="Actual vs Predicted Sales",
        xaxis_title="Date",
        yaxis_title="Sales ($)",
        template="plotly_white",
        height=500
    )
    st.plotly_chart(fig_pred, use_container_width=True)
    
    # Future forecast
    st.subheader(f"Future Forecast ({forecast_days} days)")
    
    # Generate future data (simplified)
    last_date = filtered_df['date'].max()
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=forecast_days, freq='D')
    
    # Create future feature data (simplified assumptions)
    future_data = {
        'marketing_spend': np.random.normal(filtered_df['marketing_spend'].mean(), 
                                          filtered_df['marketing_spend'].std(), forecast_days),
        'temperature': 20 + 15 * np.sin(2 * np.pi * np.arange(forecast_days) / 365.25),
        'promotion': np.random.choice([0, 1], forecast_days, p=[0.8, 0.2]),
        'competitor_price': np.random.normal(filtered_df['competitor_price'].mean(), 
                                           filtered_df['competitor_price'].std(), forecast_days),
        'website_visits': np.random.poisson(filtered_df['website_visits'].mean(), forecast_days),
        'day_of_week': [(last_date + pd.Timedelta(days=i+1)).dayofweek for i in range(forecast_days)],
        'month': [(last_date + pd.Timedelta(days=i+1)).month for i in range(forecast_days)],
        'quarter': [(last_date + pd.Timedelta(days=i+1)).quarter for i in range(forecast_days)],
        'is_weekend': [1 if (last_date + pd.Timedelta(days=i+1)).dayofweek >= 5 else 0 for i in range(forecast_days)]
    }
    
    future_df = pd.DataFrame(future_data)
    future_predictions = model.predict(future_df)
    
    # Forecast chart
    fig_forecast = go.Figure()
    
    # Historical data
    fig_forecast.add_trace(go.Scatter(
        x=filtered_df['date'][-30:],
        y=filtered_df['sales'][-30:],
        mode='lines',
        name='Historical Sales',
        line=dict(color='#667eea', width=2)
    ))
    
    # Future predictions
    fig_forecast.add_trace(go.Scatter(
        x=future_dates,
        y=future_predictions,
        mode='lines+markers',
        name='Forecast',
        line=dict(color='#ff6b6b', width=2, dash='dash')
    ))
    
    fig_forecast.update_layout(
        title="Sales Forecast",
        xaxis_title="Date",
        yaxis_title="Sales ($)",
        template="plotly_white",
        height=500
    )
    st.plotly_chart(fig_forecast, use_container_width=True)
    
    # Forecast summary
    forecast_total = future_predictions.sum()
    forecast_avg = future_predictions.mean()
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Forecast Total", f"${forecast_total:,.0f}")
    with col2:
        st.metric("Forecast Average", f"${forecast_avg:,.0f}")

with tab3:
    st.header("Advanced Analytics")
    
    # Feature importance (for Random Forest)
    if model_type == "Random Forest":
        st.subheader("Feature Importance")
        
        feature_importance = pd.DataFrame({
            'feature': feature_columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        fig_importance = px.bar(
            feature_importance, 
            x='importance', 
            y='feature',
            orientation='h',
            title="Feature Importance",
            color_discrete_sequence=['#667eea']
        )
        fig_importance.update_layout(template="plotly_white")
        st.plotly_chart(fig_importance, use_container_width=True)
    
    # Correlation matrix
    st.subheader("Feature Correlations")
    
    corr_matrix = filtered_df[feature_columns + ['sales']].corr()
    
    fig_corr = px.imshow(
        corr_matrix,
        text_auto=True,
        aspect="auto",
        title="Feature Correlation Matrix",
        color_continuous_scale='RdBu'
    )
    fig_corr.update_layout(template="plotly_white")
    st.plotly_chart(fig_corr, use_container_width=True)
    
    # Seasonal decomposition
    st.subheader("Seasonal Analysis")
    
    # Monthly sales trend
    monthly_sales = filtered_df.groupby('month')['sales'].mean().reset_index()
    months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
              'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    monthly_sales['month_name'] = [months[i-1] for i in monthly_sales['month']]
    
    fig_seasonal = px.line(
        monthly_sales, 
        x='month_name', 
        y='sales',
        title="Average Sales by Month",
        markers=True
    )
    fig_seasonal.update_layout(template="plotly_white")
    st.plotly_chart(fig_seasonal, use_container_width=True)

with tab4:
    st.header("Model Performance")
    
    # Residual analysis
    st.subheader("Residual Analysis")
    
    residuals = y_test - y_pred
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig_residual = px.scatter(
            x=y_pred, 
            y=residuals,
            title="Residuals vs Predicted",
            labels={'x': 'Predicted Sales', 'y': 'Residuals'}
        )
        fig_residual.add_hline(y=0, line_dash="dash", line_color="red")
        fig_residual.update_layout(template="plotly_white")
        st.plotly_chart(fig_residual, use_container_width=True)
    
    with col2:
        fig_residual_hist = px.histogram(
            x=residuals,
            title="Residual Distribution",
            nbins=20
        )
        fig_residual_hist.update_layout(template="plotly_white")
        st.plotly_chart(fig_residual_hist, use_container_width=True)
    
    # Performance metrics summary
    st.subheader("Performance Summary")
    
    metrics_df = pd.DataFrame({
        'Metric': ['Mean Absolute Error', 'Root Mean Square Error', 'R² Score'],
        'Value': [f'${mae:.2f}', f'${rmse:.2f}', f'{r2:.3f}'],
        'Description': [
            'Average absolute difference between actual and predicted values',
            'Square root of average squared differences',
            'Proportion of variance explained by the model'
        ]
    })
    
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>Predictive Analytics Dashboard | Built with Streamlit & Scikit-learn</p>
</div>
""", unsafe_allow_html=True)
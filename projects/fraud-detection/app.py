import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import cross_val_score
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🔒",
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
    .fraud-alert {
        background-color: #f8d7da;
        color: #721c24;
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #dc3545;
        margin: 10px 0;
    }
    .safe-transaction {
        background-color: #d4edda;
        color: #155724;
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #28a745;
        margin: 10px 0;
    }
    .suspicious-transaction {
        background-color: #fff3cd;
        color: #856404;
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #ffc107;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# Title and description
st.title("🔒 Fraud Detection System")
st.markdown("---")
st.markdown("""
Advanced fraud detection system using machine learning to identify suspicious transactions and patterns.
Analyze transaction data and detect anomalies in real-time.
""")

# Initialize session state
if 'fraud_model' not in st.session_state:
    st.session_state.fraud_model = None
if 'scaler' not in st.session_state:
    st.session_state.scaler = None
if 'sample_data' not in st.session_state:
    st.session_state.sample_data = None

# Generate sample transaction data
@st.cache_data
def generate_transaction_data():
    """Generate realistic transaction data with fraud cases"""
    np.random.seed(42)
    
    # Generate normal transactions
    n_normal = 8000
    normal_transactions = {
        'transaction_id': [f'T{i:06d}' for i in range(n_normal)],
        'amount': np.random.lognormal(mean=3, sigma=1, size=n_normal),
        'merchant_category': np.random.choice(['grocery', 'gas', 'restaurant', 'retail', 'online'], n_normal),
        'hour': np.random.choice(range(6, 23), n_normal),  # Normal hours
        'day_of_week': np.random.choice(range(7), n_normal),
        'account_age_days': np.random.randint(30, 3650, n_normal),
        'num_transactions_today': np.random.poisson(3, n_normal),
        'avg_transaction_amount': np.random.normal(100, 50, n_normal),
        'time_since_last_transaction': np.random.exponential(60, n_normal),  # minutes
        'is_weekend': np.random.choice([0, 1], n_normal, p=[0.7, 0.3]),
        'merchant_risk_score': np.random.beta(2, 5, n_normal),
        'distance_from_home': np.random.gamma(2, 10, n_normal),
        'is_fraud': [0] * n_normal
    }
    
    # Generate fraudulent transactions
    n_fraud = 2000
    fraud_transactions = {
        'transaction_id': [f'F{i:06d}' for i in range(n_fraud)],
        'amount': np.random.lognormal(mean=5, sigma=1.5, size=n_fraud),  # Higher amounts
        'merchant_category': np.random.choice(['online', 'retail', 'cash_advance'], n_fraud),
        'hour': np.random.choice(list(range(0, 6)) + list(range(23, 24)), n_fraud),  # Unusual hours
        'day_of_week': np.random.choice(range(7), n_fraud),
        'account_age_days': np.random.randint(1, 365, n_fraud),  # Newer accounts
        'num_transactions_today': np.random.poisson(8, n_fraud),  # More transactions
        'avg_transaction_amount': np.random.normal(200, 100, n_fraud),
        'time_since_last_transaction': np.random.exponential(10, n_fraud),  # Rapid succession
        'is_weekend': np.random.choice([0, 1], n_fraud, p=[0.5, 0.5]),
        'merchant_risk_score': np.random.beta(5, 2, n_fraud),  # Higher risk merchants
        'distance_from_home': np.random.gamma(5, 20, n_fraud),  # Further from home
        'is_fraud': [1] * n_fraud
    }
    
    # Combine datasets
    all_data = {}
    for key in normal_transactions.keys():
        all_data[key] = normal_transactions[key] + fraud_transactions[key]
    
    df = pd.DataFrame(all_data)
    
    # Add derived features
    df['amount_zscore'] = (df['amount'] - df['amount'].mean()) / df['amount'].std()
    df['is_high_amount'] = (df['amount'] > df['amount'].quantile(0.95)).astype(int)
    df['is_unusual_hour'] = df['hour'].isin([0, 1, 2, 3, 4, 5, 23]).astype(int)
    df['rapid_transactions'] = (df['time_since_last_transaction'] < 10).astype(int)
    df['new_account'] = (df['account_age_days'] < 30).astype(int)
    df['high_risk_merchant'] = (df['merchant_risk_score'] > 0.8).astype(int)
    df['far_from_home'] = (df['distance_from_home'] > 100).astype(int)
    
    # Shuffle the data
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    return df

# Sidebar for controls
st.sidebar.header("🔧 Detection Controls")

# Data source selection
data_source = st.sidebar.selectbox(
    "Data Source",
    ["Use Sample Data", "Upload CSV File"]
)

# Load data
if data_source == "Use Sample Data":
    if st.session_state.sample_data is None:
        st.session_state.sample_data = generate_transaction_data()
    df = st.session_state.sample_data
else:
    uploaded_file = st.sidebar.file_uploader("Upload CSV", type=['csv'])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        st.warning("Please upload a CSV file")
        st.stop()

# Model selection
model_type = st.sidebar.selectbox(
    "Detection Model",
    ["Random Forest", "Logistic Regression", "Isolation Forest"]
)

# Threshold for fraud detection
fraud_threshold = st.sidebar.slider(
    "Fraud Probability Threshold",
    0.1, 0.9, 0.5, 0.1
)

# Main content tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Overview", "🤖 Model Training", "🚨 Detection", "📈 Analytics", "⚠️ Alerts"])

with tab1:
    st.header("Transaction Overview")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_transactions = len(df)
        st.metric("Total Transactions", f"{total_transactions:,}")
    
    with col2:
        fraud_count = df['is_fraud'].sum()
        st.metric("Fraud Cases", f"{fraud_count:,}")
    
    with col3:
        fraud_rate = (fraud_count / total_transactions) * 100
        st.metric("Fraud Rate", f"{fraud_rate:.2f}%")
    
    with col4:
        total_amount = df['amount'].sum()
        st.metric("Total Amount", f"${total_amount:,.2f}")
    
    # Fraud distribution
    st.subheader("Fraud vs Normal Transactions")
    
    fraud_counts = df['is_fraud'].value_counts()
    labels = ['Normal', 'Fraud']
    
    fig_pie = px.pie(
        values=fraud_counts.values,
        names=labels,
        title="Transaction Distribution",
        color_discrete_map={
            'Normal': '#28a745',
            'Fraud': '#dc3545'
        }
    )
    fig_pie.update_layout(template="plotly_white")
    st.plotly_chart(fig_pie, use_container_width=True)
    
    # Amount distribution
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Amount Distribution by Transaction Type")
        
        fig_box = px.box(
            df,
            x='is_fraud',
            y='amount',
            title="Transaction Amount Distribution",
            color='is_fraud',
            color_discrete_map={0: '#28a745', 1: '#dc3545'}
        )
        fig_box.update_xaxes(ticktext=['Normal', 'Fraud'], tickvals=[0, 1])
        fig_box.update_layout(template="plotly_white")
        st.plotly_chart(fig_box, use_container_width=True)
    
    with col2:
        st.subheader("Transactions by Hour")
        
        hourly_fraud = df.groupby(['hour', 'is_fraud']).size().reset_index(name='count')
        
        fig_hour = px.bar(
            hourly_fraud,
            x='hour',
            y='count',
            color='is_fraud',
            title="Transactions by Hour of Day",
            color_discrete_map={0: '#28a745', 1: '#dc3545'}
        )
        fig_hour.update_layout(template="plotly_white")
        st.plotly_chart(fig_hour, use_container_width=True)
    
    # Recent transactions
    st.subheader("Recent Transactions Sample")
    sample_df = df.head(10)[['transaction_id', 'amount', 'merchant_category', 'hour', 'is_fraud']]
    st.dataframe(sample_df, use_container_width=True)

with tab2:
    st.header("Model Training & Evaluation")
    
    # Feature selection
    feature_columns = [
        'amount', 'hour', 'day_of_week', 'account_age_days',
        'num_transactions_today', 'avg_transaction_amount',
        'time_since_last_transaction', 'is_weekend', 'merchant_risk_score',
        'distance_from_home', 'amount_zscore', 'is_high_amount',
        'is_unusual_hour', 'rapid_transactions', 'new_account',
        'high_risk_merchant', 'far_from_home'
    ]
    
    # One-hot encode categorical variables
    df_encoded = pd.get_dummies(df, columns=['merchant_category'], prefix='merchant')
    
    # Update feature columns to include encoded features
    encoded_features = [col for col in df_encoded.columns if col.startswith('merchant_')]
    all_features = feature_columns + encoded_features
    
    # Prepare data
    X = df_encoded[all_features]
    y = df_encoded['is_fraud']
    
    # Train model
    if st.button("Train Fraud Detection Model"):
        with st.spinner("Training model..."):
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Train selected model
            if model_type == "Random Forest":
                model = RandomForestClassifier(
                    n_estimators=100,
                    random_state=42,
                    class_weight='balanced'
                )
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                y_pred_proba = model.predict_proba(X_test)[:, 1]
                
            elif model_type == "Logistic Regression":
                model = LogisticRegression(
                    random_state=42,
                    class_weight='balanced',
                    max_iter=1000
                )
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
                y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
                
            else:  # Isolation Forest
                model = IsolationForest(
                    contamination=0.1,
                    random_state=42
                )
                model.fit(X_train_scaled[y_train == 0])  # Train only on normal transactions
                y_pred = model.predict(X_test_scaled)
                y_pred = [1 if x == -1 else 0 for x in y_pred]  # Convert to binary
                y_pred_proba = model.decision_function(X_test_scaled)
                y_pred_proba = (y_pred_proba - y_pred_proba.min()) / (y_pred_proba.max() - y_pred_proba.min())
            
            # Store in session state
            st.session_state.fraud_model = model
            st.session_state.scaler = scaler
            
            # Evaluation metrics
            if model_type != "Isolation Forest":
                auc_score = roc_auc_score(y_test, y_pred_proba)
                st.success(f"Model trained successfully! AUC Score: {auc_score:.3f}")
            else:
                st.success("Isolation Forest model trained successfully!")
            
            # Confusion matrix
            cm = confusion_matrix(y_test, y_pred)
            
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                title="Confusion Matrix",
                labels=dict(x="Predicted", y="Actual"),
                color_continuous_scale='Blues'
            )
            fig_cm.update_layout(template="plotly_white")
            st.plotly_chart(fig_cm, use_container_width=True)
            
            # Classification report
            st.subheader("Classification Report")
            report = classification_report(y_test, y_pred, output_dict=True)
            report_df = pd.DataFrame(report).transpose()
            st.dataframe(report_df, use_container_width=True)
            
            # ROC Curve
            if model_type != "Isolation Forest":
                fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
                
                fig_roc = go.Figure()
                fig_roc.add_trace(go.Scatter(
                    x=fpr, y=tpr,
                    mode='lines',
                    name=f'ROC Curve (AUC = {auc_score:.3f})',
                    line=dict(color='#667eea', width=3)
                ))
                fig_roc.add_trace(go.Scatter(
                    x=[0, 1], y=[0, 1],
                    mode='lines',
                    name='Random Classifier',
                    line=dict(color='red', dash='dash')
                ))
                fig_roc.update_layout(
                    title="ROC Curve",
                    xaxis_title="False Positive Rate",
                    yaxis_title="True Positive Rate",
                    template="plotly_white"
                )
                st.plotly_chart(fig_roc, use_container_width=True)
            
            # Feature importance (for tree-based models)
            if model_type == "Random Forest":
                st.subheader("Feature Importance")
                
                feature_importance = pd.DataFrame({
                    'feature': all_features,
                    'importance': model.feature_importances_
                }).sort_values('importance', ascending=False)
                
                fig_importance = px.bar(
                    feature_importance.head(10),
                    x='importance',
                    y='feature',
                    orientation='h',
                    title="Top 10 Most Important Features",
                    color_discrete_sequence=['#667eea']
                )
                fig_importance.update_layout(template="plotly_white")
                st.plotly_chart(fig_importance, use_container_width=True)

with tab3:
    st.header("Real-time Fraud Detection")
    
    if st.session_state.fraud_model is not None:
        # Predict on all data
        X_all = df_encoded[all_features]
        
        if model_type == "Logistic Regression":
            X_all_scaled = st.session_state.scaler.transform(X_all)
            fraud_probabilities = st.session_state.fraud_model.predict_proba(X_all_scaled)[:, 1]
        elif model_type == "Random Forest":
            fraud_probabilities = st.session_state.fraud_model.predict_proba(X_all)[:, 1]
        else:  # Isolation Forest
            X_all_scaled = st.session_state.scaler.transform(X_all)
            decision_scores = st.session_state.fraud_model.decision_function(X_all_scaled)
            fraud_probabilities = (decision_scores - decision_scores.min()) / (decision_scores.max() - decision_scores.min())
        
        # Add predictions to dataframe
        df_results = df.copy()
        df_results['fraud_probability'] = fraud_probabilities
        df_results['predicted_fraud'] = (fraud_probabilities > fraud_threshold).astype(int)
        
        # Filter options
        col1, col2 = st.columns(2)
        with col1:
            min_amount = st.number_input("Min Amount", 0.0, float(df['amount'].max()), 0.0)
        with col2:
            max_amount = st.number_input("Max Amount", 0.0, float(df['amount'].max()), float(df['amount'].max()))
        
        # Apply filters
        filtered_df = df_results[
            (df_results['amount'] >= min_amount) & 
            (df_results['amount'] <= max_amount)
        ]
        
        # Show high-risk transactions
        st.subheader("High-Risk Transactions")
        high_risk = filtered_df[filtered_df['fraud_probability'] > fraud_threshold].sort_values('fraud_probability', ascending=False)
        
        for idx, row in high_risk.head(10).iterrows():
            fraud_prob = row['fraud_probability']
            is_actual_fraud = row['is_fraud']
            
            if is_actual_fraud:
                st.markdown(f"""
                <div class="fraud-alert">
                    <strong>🚨 CONFIRMED FRAUD</strong> (Probability: {fraud_prob:.2f})<br>
                    Transaction ID: {row['transaction_id']} | Amount: ${row['amount']:.2f} | 
                    Merchant: {row['merchant_category']} | Hour: {row['hour']}
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="suspicious-transaction">
                    <strong>⚠️ SUSPICIOUS</strong> (Probability: {fraud_prob:.2f})<br>
                    Transaction ID: {row['transaction_id']} | Amount: ${row['amount']:.2f} | 
                    Merchant: {row['merchant_category']} | Hour: {row['hour']}
                </div>
                """, unsafe_allow_html=True)
        
        # Detection performance
        st.subheader("Detection Performance")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            detected_fraud = filtered_df[filtered_df['predicted_fraud'] == 1]
            st.metric("Flagged Transactions", len(detected_fraud))
        
        with col2:
            true_positives = len(detected_fraud[detected_fraud['is_fraud'] == 1])
            st.metric("True Positives", true_positives)
        
        with col3:
            false_positives = len(detected_fraud[detected_fraud['is_fraud'] == 0])
            st.metric("False Positives", false_positives)
        
        with col4:
            if len(detected_fraud) > 0:
                precision = true_positives / len(detected_fraud)
                st.metric("Precision", f"{precision:.3f}")
            else:
                st.metric("Precision", "N/A")
        
        # Fraud probability distribution
        st.subheader("Fraud Probability Distribution")
        
        fig_prob = px.histogram(
            filtered_df,
            x='fraud_probability',
            color='is_fraud',
            title="Distribution of Fraud Probabilities",
            color_discrete_map={0: '#28a745', 1: '#dc3545'},
            nbins=50
        )
        fig_prob.add_vline(x=fraud_threshold, line_dash="dash", line_color="orange", 
                          annotation_text="Threshold")
        fig_prob.update_layout(template="plotly_white")
        st.plotly_chart(fig_prob, use_container_width=True)
        
        # Download results
        csv = df_results.to_csv(index=False)
        st.download_button(
            label="Download Detection Results",
            data=csv,
            file_name="fraud_detection_results.csv",
            mime="text/csv"
        )
    
    else:
        st.info("Please train a model first to perform fraud detection.")

with tab4:
    st.header("Fraud Analytics")
    
    # Fraud patterns analysis
    st.subheader("Fraud Patterns")
    
    fraud_df = df[df['is_fraud'] == 1]
    normal_df = df[df['is_fraud'] == 0]
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Fraud by Merchant Category")
        
        fraud_by_merchant = fraud_df['merchant_category'].value_counts()
        
        fig_merchant = px.bar(
            x=fraud_by_merchant.index,
            y=fraud_by_merchant.values,
            title="Fraud Cases by Merchant Category",
            color_discrete_sequence=['#dc3545']
        )
        fig_merchant.update_layout(template="plotly_white")
        st.plotly_chart(fig_merchant, use_container_width=True)
    
    with col2:
        st.subheader("Fraud by Time of Day")
        
        fraud_by_hour = fraud_df['hour'].value_counts().sort_index()
        
        fig_hour_fraud = px.bar(
            x=fraud_by_hour.index,
            y=fraud_by_hour.values,
            title="Fraud Cases by Hour",
            color_discrete_sequence=['#dc3545']
        )
        fig_hour_fraud.update_layout(template="plotly_white")
        st.plotly_chart(fig_hour_fraud, use_container_width=True)
    
    # Risk factors correlation
    st.subheader("Risk Factors Analysis")
    
    risk_factors = [
        'amount', 'merchant_risk_score', 'distance_from_home',
        'time_since_last_transaction', 'account_age_days'
    ]
    
    correlation_with_fraud = []
    for factor in risk_factors:
        corr = df[factor].corr(df['is_fraud'])
        correlation_with_fraud.append(corr)
    
    fig_corr = px.bar(
        x=risk_factors,
        y=correlation_with_fraud,
        title="Correlation of Risk Factors with Fraud",
        color_discrete_sequence=['#667eea']
    )
    fig_corr.update_layout(template="plotly_white")
    st.plotly_chart(fig_corr, use_container_width=True)
    
    # Fraud trends
    st.subheader("Fraud Trends")
    
    # Add fake dates for demonstration
    df['date'] = pd.date_range(start='2023-01-01', periods=len(df), freq='H')
    df['day'] = df['date'].dt.date
    
    daily_fraud = df.groupby(['day', 'is_fraud']).size().reset_index(name='count')
    
    fig_trend = px.line(
        daily_fraud,
        x='day',
        y='count',
        color='is_fraud',
        title="Daily Fraud vs Normal Transactions",
        color_discrete_map={0: '#28a745', 1: '#dc3545'}
    )
    fig_trend.update_layout(template="plotly_white")
    st.plotly_chart(fig_trend, use_container_width=True)

with tab5:
    st.header("Fraud Alerts & Monitoring")
    
    if st.session_state.fraud_model is not None:
        # Real-time monitoring simulation
        st.subheader("Real-time Monitoring Dashboard")
        
        # Get latest transactions (simulated)
        latest_transactions = df.tail(20)
        
        # Predict fraud for latest transactions
        X_latest = df_encoded[all_features].tail(20)
        
        if model_type == "Logistic Regression":
            X_latest_scaled = st.session_state.scaler.transform(X_latest)
            latest_probabilities = st.session_state.fraud_model.predict_proba(X_latest_scaled)[:, 1]
        elif model_type == "Random Forest":
            latest_probabilities = st.session_state.fraud_model.predict_proba(X_latest)[:, 1]
        else:  # Isolation Forest
            X_latest_scaled = st.session_state.scaler.transform(X_latest)
            decision_scores = st.session_state.fraud_model.decision_function(X_latest_scaled)
            latest_probabilities = (decision_scores - decision_scores.min()) / (decision_scores.max() - decision_scores.min())
        
        # Create alerts
        alerts = []
        for i, (idx, row) in enumerate(latest_transactions.iterrows()):
            prob = latest_probabilities[i]
            if prob > fraud_threshold:
                alerts.append({
                    'transaction_id': row['transaction_id'],
                    'amount': row['amount'],
                    'probability': prob,
                    'risk_level': 'HIGH' if prob > 0.8 else 'MEDIUM',
                    'merchant': row['merchant_category'],
                    'hour': row['hour']
                })
        
        # Display alerts
        if alerts:
            st.subheader("🚨 Active Fraud Alerts")
            
            for alert in alerts:
                risk_color = "#dc3545" if alert['risk_level'] == 'HIGH' else "#ffc107"
                st.markdown(f"""
                <div style="background-color: {risk_color}20; border-left: 4px solid {risk_color}; padding: 15px; margin: 10px 0; border-radius: 5px;">
                    <strong>{alert['risk_level']} RISK ALERT</strong><br>
                    Transaction: {alert['transaction_id']} | Amount: ${alert['amount']:.2f}<br>
                    Fraud Probability: {alert['probability']:.2f} | Merchant: {alert['merchant']}<br>
                    Time: {alert['hour']}:00
                </div>
                """, unsafe_allow_html=True)
        else:
            st.success("✅ No fraud alerts in the last 20 transactions")
        
        # Alert statistics
        st.subheader("Alert Statistics")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            total_alerts = len(alerts)
            st.metric("Total Alerts", total_alerts)
        
        with col2:
            high_risk_alerts = len([a for a in alerts if a['risk_level'] == 'HIGH'])
            st.metric("High Risk Alerts", high_risk_alerts)
        
        with col3:
            if total_alerts > 0:
                avg_risk = np.mean([a['probability'] for a in alerts])
                st.metric("Average Risk Score", f"{avg_risk:.2f}")
            else:
                st.metric("Average Risk Score", "0.00")
        
        # Alert summary table
        if alerts:
            st.subheader("Alert Summary")
            alerts_df = pd.DataFrame(alerts)
            st.dataframe(alerts_df, use_container_width=True)
    
    else:
        st.info("Please train a model first to enable fraud monitoring.")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>Fraud Detection System | Built with Streamlit & Scikit-learn</p>
</div>
""", unsafe_allow_html=True)
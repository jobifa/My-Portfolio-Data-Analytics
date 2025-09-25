import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📉",
    layout="wide"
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
    .churn-risk-high {
        background-color: #f8d7da;
        color: #721c24;
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #dc3545;
        margin: 10px 0;
    }
    .churn-risk-medium {
        background-color: #fff3cd;
        color: #856404;
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #ffc107;
        margin: 10px 0;
    }
    .churn-risk-low {
        background-color: #d4edda;
        color: #155724;
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #28a745;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.title("📉 Customer Churn Prediction")
st.markdown("---")
st.markdown("Predict customer churn using machine learning to retain valuable customers")

# Generate sample customer data
@st.cache_data
def generate_customer_data():
    np.random.seed(42)
    n_customers = 2000
    
    # Generate customer features
    data = {
        'customer_id': [f'CUST_{i:06d}' for i in range(1, n_customers + 1)],
        'tenure_months': np.random.randint(1, 73, n_customers),
        'monthly_charges': np.random.normal(65, 20, n_customers),
        'total_charges': np.random.normal(2000, 1500, n_customers),
        'contract_type': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_customers, p=[0.55, 0.25, 0.20]),
        'payment_method': np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer', 'Credit card'], n_customers),
        'internet_service': np.random.choice(['DSL', 'Fiber optic', 'No'], n_customers, p=[0.4, 0.45, 0.15]),
        'online_security': np.random.choice(['Yes', 'No'], n_customers, p=[0.35, 0.65]),
        'tech_support': np.random.choice(['Yes', 'No'], n_customers, p=[0.3, 0.7]),
        'streaming_tv': np.random.choice(['Yes', 'No'], n_customers, p=[0.4, 0.6]),
        'streaming_movies': np.random.choice(['Yes', 'No'], n_customers, p=[0.4, 0.6]),
        'paperless_billing': np.random.choice(['Yes', 'No'], n_customers, p=[0.6, 0.4]),
        'senior_citizen': np.random.choice([0, 1], n_customers, p=[0.84, 0.16]),
        'partner': np.random.choice(['Yes', 'No'], n_customers, p=[0.5, 0.5]),
        'dependents': np.random.choice(['Yes', 'No'], n_customers, p=[0.3, 0.7]),
        'multiple_lines': np.random.choice(['Yes', 'No'], n_customers, p=[0.45, 0.55]),
        'device_protection': np.random.choice(['Yes', 'No'], n_customers, p=[0.35, 0.65]),
        'online_backup': np.random.choice(['Yes', 'No'], n_customers, p=[0.35, 0.65])
    }
    
    # Ensure realistic values
    data['monthly_charges'] = np.clip(data['monthly_charges'], 20, 120)
    data['total_charges'] = np.clip(data['total_charges'], 100, 8000)
    
    # Create churn based on logical patterns
    churn_prob = np.zeros(n_customers)
    
    for i in range(n_customers):
        # Base probability
        prob = 0.1
        
        # Contract type influence
        if data['contract_type'][i] == 'Month-to-month':
            prob += 0.3
        elif data['contract_type'][i] == 'One year':
            prob += 0.1
        
        # Tenure influence (shorter tenure = higher churn)
        if data['tenure_months'][i] < 12:
            prob += 0.25
        elif data['tenure_months'][i] < 24:
            prob += 0.15
        
        # Monthly charges influence
        if data['monthly_charges'][i] > 80:
            prob += 0.2
        
        # Service satisfaction
        if data['tech_support'][i] == 'No':
            prob += 0.15
        if data['online_security'][i] == 'No':
            prob += 0.1
        
        # Payment method
        if data['payment_method'][i] == 'Electronic check':
            prob += 0.1
        
        # Senior citizen
        if data['senior_citizen'][i] == 1:
            prob += 0.05
        
        churn_prob[i] = min(prob, 0.8)  # Cap at 80%
    
    # Generate actual churn
    data['churn'] = np.random.binomial(1, churn_prob, n_customers)
    
    return pd.DataFrame(data)

# Load data
df = generate_customer_data()

# Sidebar
st.sidebar.header("🎯 Prediction Settings")

# Model selection
model_type = st.sidebar.selectbox(
    "Choose Model",
    ["Random Forest", "Gradient Boosting", "Logistic Regression"]
)

# Risk threshold
risk_threshold = st.sidebar.slider("Churn Risk Threshold", 0.1, 0.9, 0.5, 0.1)

# Customer selection for individual prediction
customer_id = st.sidebar.selectbox("Select Customer for Analysis", df['customer_id'].tolist())

# Main content
tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Overview", "🤖 Model Training", "🎯 Predictions", "📈 Analytics", "💡 Insights"])

with tab1:
    st.header("Customer Base Overview")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Customers", len(df))
    
    with col2:
        churn_count = df['churn'].sum()
        st.metric("Churned Customers", churn_count)
    
    with col3:
        churn_rate = (churn_count / len(df)) * 100
        st.metric("Churn Rate", f"{churn_rate:.1f}%")
    
    with col4:
        avg_tenure = df['tenure_months'].mean()
        st.metric("Avg Tenure", f"{avg_tenure:.1f} months")
    
    # Churn distribution
    st.subheader("Churn Distribution")
    
    churn_counts = df['churn'].value_counts()
    labels = ['Active', 'Churned']
    
    fig_pie = px.pie(
        values=churn_counts.values,
        names=labels,
        title="Customer Status Distribution",
        color_discrete_map={'Active': '#28a745', 'Churned': '#dc3545'}
    )
    fig_pie.update_layout(template="plotly_white")
    st.plotly_chart(fig_pie, use_container_width=True)
    
    # Feature distributions
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Tenure vs Churn")
        
        fig_tenure = px.box(
            df,
            x='churn',
            y='tenure_months',
            title="Tenure Distribution by Churn Status",
            color='churn',
            color_discrete_map={0: '#28a745', 1: '#dc3545'}
        )
        fig_tenure.update_xaxes(ticktext=['Active', 'Churned'], tickvals=[0, 1])
        fig_tenure.update_layout(template="plotly_white")
        st.plotly_chart(fig_tenure, use_container_width=True)
    
    with col2:
        st.subheader("Monthly Charges vs Churn")
        
        fig_charges = px.box(
            df,
            x='churn',
            y='monthly_charges',
            title="Monthly Charges by Churn Status",
            color='churn',
            color_discrete_map={0: '#28a745', 1: '#dc3545'}
        )
        fig_charges.update_xaxes(ticktext=['Active', 'Churned'], tickvals=[0, 1])
        fig_charges.update_layout(template="plotly_white")
        st.plotly_chart(fig_charges, use_container_width=True)
    
    # Contract type analysis
    st.subheader("Churn by Contract Type")
    
    contract_churn = df.groupby('contract_type')['churn'].agg(['count', 'sum']).reset_index()
    contract_churn['churn_rate'] = (contract_churn['sum'] / contract_churn['count']) * 100
    
    fig_contract = px.bar(
        contract_churn,
        x='contract_type',
        y='churn_rate',
        title="Churn Rate by Contract Type",
        color='churn_rate',
        color_continuous_scale='Reds'
    )
    fig_contract.update_layout(template="plotly_white")
    st.plotly_chart(fig_contract, use_container_width=True)

with tab2:
    st.header("Model Training & Evaluation")
    
    # Prepare data for modeling
    # Encode categorical variables
    df_encoded = df.copy()
    categorical_columns = ['contract_type', 'payment_method', 'internet_service', 
                          'online_security', 'tech_support', 'streaming_tv', 
                          'streaming_movies', 'paperless_billing', 'partner', 
                          'dependents', 'multiple_lines', 'device_protection', 'online_backup']
    
    # Convert categorical to dummy variables
    df_encoded = pd.get_dummies(df_encoded, columns=categorical_columns, prefix=categorical_columns)
    
    # Select features
    feature_columns = [col for col in df_encoded.columns if col not in ['customer_id', 'churn']]
    X = df_encoded[feature_columns]
    y = df_encoded['churn']
    
    # Train model
    if st.button("Train Churn Prediction Model"):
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
                
            elif model_type == "Gradient Boosting":
                model = GradientBoostingClassifier(
                    n_estimators=100,
                    random_state=42
                )
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                y_pred_proba = model.predict_proba(X_test)[:, 1]
                
            else:  # Logistic Regression
                model = LogisticRegression(
                    random_state=42,
                    class_weight='balanced',
                    max_iter=1000
                )
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
                y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
            
            # Store in session state
            st.session_state.churn_model = model
            st.session_state.churn_scaler = scaler
            st.session_state.feature_columns = feature_columns
            
            # Evaluation metrics
            auc_score = roc_auc_score(y_test, y_pred_proba)
            st.success(f"Model trained successfully! AUC Score: {auc_score:.3f}")
            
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
            if model_type in ["Random Forest", "Gradient Boosting"]:
                st.subheader("Feature Importance")
                
                feature_importance = pd.DataFrame({
                    'feature': feature_columns,
                    'importance': model.feature_importances_
                }).sort_values('importance', ascending=False)
                
                fig_importance = px.bar(
                    feature_importance.head(15),
                    x='importance',
                    y='feature',
                    orientation='h',
                    title="Top 15 Most Important Features",
                    color_discrete_sequence=['#667eea']
                )
                fig_importance.update_layout(template="plotly_white")
                st.plotly_chart(fig_importance, use_container_width=True)

with tab3:
    st.header("Churn Risk Predictions")
    
    if hasattr(st.session_state, 'churn_model'):
        # Predict churn for all customers
        X_all = df_encoded[st.session_state.feature_columns]
        
        if model_type == "Logistic Regression":
            X_all_scaled = st.session_state.churn_scaler.transform(X_all)
            churn_probabilities = st.session_state.churn_model.predict_proba(X_all_scaled)[:, 1]
        else:
            churn_probabilities = st.session_state.churn_model.predict_proba(X_all)[:, 1]
        
        # Add predictions to dataframe
        df_results = df.copy()
        df_results['churn_probability'] = churn_probabilities
        df_results['predicted_churn'] = (churn_probabilities > risk_threshold).astype(int)
        df_results['risk_level'] = pd.cut(
            churn_probabilities, 
            bins=[0, 0.3, 0.7, 1.0], 
            labels=['Low', 'Medium', 'High']
        )
        
        # Overall prediction summary
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            high_risk = len(df_results[df_results['risk_level'] == 'High'])
            st.metric("High Risk Customers", high_risk)
        
        with col2:
            medium_risk = len(df_results[df_results['risk_level'] == 'Medium'])
            st.metric("Medium Risk Customers", medium_risk)
        
        with col3:
            low_risk = len(df_results[df_results['risk_level'] == 'Low'])
            st.metric("Low Risk Customers", low_risk)
        
        with col4:
            avg_risk = churn_probabilities.mean()
            st.metric("Average Risk Score", f"{avg_risk:.3f}")
        
        # Individual customer analysis
        st.subheader("Individual Customer Analysis")
        
        customer_data = df_results[df_results['customer_id'] == customer_id].iloc[0]
        risk_score = customer_data['churn_probability']
        risk_level = customer_data['risk_level']
        
        if risk_level == 'High':
            st.markdown(f"""
            <div class="churn-risk-high">
                <h4>🚨 HIGH CHURN RISK</h4>
                <p><strong>Customer ID:</strong> {customer_id}</p>
                <p><strong>Risk Score:</strong> {risk_score:.3f}</p>
                <p><strong>Recommendation:</strong> Immediate intervention required. Contact customer with retention offer.</p>
            </div>
            """, unsafe_allow_html=True)
        elif risk_level == 'Medium':
            st.markdown(f"""
            <div class="churn-risk-medium">
                <h4>⚠️ MEDIUM CHURN RISK</h4>
                <p><strong>Customer ID:</strong> {customer_id}</p>
                <p><strong>Risk Score:</strong> {risk_score:.3f}</p>
                <p><strong>Recommendation:</strong> Monitor closely and consider proactive engagement.</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="churn-risk-low">
                <h4>✅ LOW CHURN RISK</h4>
                <p><strong>Customer ID:</strong> {customer_id}</p>
                <p><strong>Risk Score:</strong> {risk_score:.3f}</p>
                <p><strong>Recommendation:</strong> Customer is stable. Focus on upselling opportunities.</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Customer details
        st.subheader("Customer Profile")
        
        customer_profile = pd.DataFrame({
            'Attribute': ['Tenure (months)', 'Monthly Charges', 'Total Charges', 'Contract Type', 'Payment Method'],
            'Value': [
                customer_data['tenure_months'],
                f"${customer_data['monthly_charges']:.2f}",
                f"${customer_data['total_charges']:.2f}",
                customer_data['contract_type'],
                customer_data['payment_method']
            ]
        })
        
        st.dataframe(customer_profile, use_container_width=True, hide_index=True)
        
        # Risk distribution
        st.subheader("Risk Distribution")
        
        fig_risk_dist = px.histogram(
            df_results,
            x='churn_probability',
            color='risk_level',
            title="Distribution of Churn Risk Scores",
            color_discrete_map={'Low': '#28a745', 'Medium': '#ffc107', 'High': '#dc3545'},
            nbins=30
        )
        fig_risk_dist.add_vline(x=risk_threshold, line_dash="dash", line_color="orange", 
                               annotation_text="Threshold")
        fig_risk_dist.update_layout(template="plotly_white")
        st.plotly_chart(fig_risk_dist, use_container_width=True)
        
        # Top at-risk customers
        st.subheader("Top 10 At-Risk Customers")
        
        at_risk_customers = df_results.sort_values('churn_probability', ascending=False).head(10)
        
        for _, customer in at_risk_customers.iterrows():
            risk_class = "churn-risk-high" if customer['risk_level'] == 'High' else "churn-risk-medium"
            st.markdown(f"""
            <div class="{risk_class}">
                <strong>Customer:</strong> {customer['customer_id']} | 
                <strong>Risk Score:</strong> {customer['churn_probability']:.3f} | 
                <strong>Tenure:</strong> {customer['tenure_months']} months | 
                <strong>Monthly Charges:</strong> ${customer['monthly_charges']:.2f}
            </div>
            """, unsafe_allow_html=True)
        
        # Download predictions
        csv = df_results.to_csv(index=False)
        st.download_button(
            label="Download Churn Predictions",
            data=csv,
            file_name="churn_predictions.csv",
            mime="text/csv"
        )
    
    else:
        st.info("Please train a model first to make churn predictions.")

with tab4:
    st.header("Churn Analytics")
    
    # Customer lifetime value impact
    st.subheader("Churn Impact Analysis")
    
    churned_customers = df[df['churn'] == 1]
    active_customers = df[df['churn'] == 0]
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        lost_revenue = churned_customers['monthly_charges'].sum()
        st.metric("Monthly Revenue Lost", f"${lost_revenue:,.2f}")
    
    with col2:
        avg_lost_value = churned_customers['total_charges'].mean()
        st.metric("Avg Customer Value Lost", f"${avg_lost_value:,.2f}")
    
    with col3:
        potential_annual_loss = lost_revenue * 12
        st.metric("Potential Annual Loss", f"${potential_annual_loss:,.2f}")
    
    # Churn by segments
    st.subheader("Churn Analysis by Segments")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Churn by tenure buckets
        df['tenure_bucket'] = pd.cut(df['tenure_months'], bins=[0, 12, 24, 36, 72], labels=['0-12', '13-24', '25-36', '37+'])
        tenure_churn = df.groupby('tenure_bucket')['churn'].agg(['count', 'sum']).reset_index()
        tenure_churn['churn_rate'] = (tenure_churn['sum'] / tenure_churn['count']) * 100
        
        fig_tenure_churn = px.bar(
            tenure_churn,
            x='tenure_bucket',
            y='churn_rate',
            title="Churn Rate by Tenure",
            color='churn_rate',
            color_continuous_scale='Reds'
        )
        fig_tenure_churn.update_layout(template="plotly_white")
        st.plotly_chart(fig_tenure_churn, use_container_width=True)
    
    with col2:
        # Churn by payment method
        payment_churn = df.groupby('payment_method')['churn'].agg(['count', 'sum']).reset_index()
        payment_churn['churn_rate'] = (payment_churn['sum'] / payment_churn['count']) * 100
        
        fig_payment_churn = px.bar(
            payment_churn,
            x='payment_method',
            y='churn_rate',
            title="Churn Rate by Payment Method",
            color='churn_rate',
            color_continuous_scale='Reds'
        )
        fig_payment_churn.update_layout(template="plotly_white", xaxis_tickangle=-45)
        st.plotly_chart(fig_payment_churn, use_container_width=True)
    
    # Service usage impact
    st.subheader("Service Usage Impact on Churn")
    
    service_features = ['online_security', 'tech_support', 'streaming_tv', 'streaming_movies', 'device_protection', 'online_backup']
    
    service_impact = []
    for service in service_features:
        yes_churn = df[df[service] == 'Yes']['churn'].mean()
        no_churn = df[df[service] == 'No']['churn'].mean()
        service_impact.append({
            'service': service,
            'with_service': yes_churn,
            'without_service': no_churn,
            'impact': no_churn - yes_churn
        })
    
    service_df = pd.DataFrame(service_impact)
    
    fig_service = px.bar(
        service_df,
        x='service',
        y='impact',
        title="Churn Rate Difference (Without Service - With Service)",
        color='impact',
        color_continuous_scale='RdYlGn_r'
    )
    fig_service.update_layout(template="plotly_white", xaxis_tickangle=-45)
    st.plotly_chart(fig_service, use_container_width=True)

with tab5:
    st.header("Business Insights & Recommendations")
    
    # Key insights
    st.subheader("Key Insights")
    
    churn_rate = (df['churn'].sum() / len(df)) * 100
    
    insights = [
        f"📊 **Current Churn Rate**: {churn_rate:.1f}% of customers have churned",
        f"💰 **Revenue Impact**: ${df[df['churn'] == 1]['monthly_charges'].sum() * 12:,.0f} annual revenue at risk",
        f"⏰ **Critical Period**: Customers are most likely to churn in the first 12 months",
        f"📋 **Contract Influence**: Month-to-month contracts show highest churn rates",
        f"💳 **Payment Risk**: Electronic check users have higher churn tendency"
    ]
    
    for insight in insights:
        st.markdown(insight)
    
    # Retention strategies
    st.subheader("Recommended Retention Strategies")
    
    strategies = [
        "🎯 **Proactive Outreach**: Contact high-risk customers with personalized retention offers",
        "📞 **Enhanced Support**: Provide additional tech support for customers without current support",
        "💡 **Service Bundling**: Offer security and backup services to reduce churn",
        "💳 **Payment Incentives**: Encourage automatic payment methods with discounts",
        "🤝 **Contract Upgrades**: Incentivize longer-term contracts with better rates",
        "👥 **Personalized Engagement**: Create targeted campaigns based on customer segments",
        "📈 **Value Communication**: Regular communication about service value and benefits",
        "🔄 **Win-back Campaigns**: Re-engage recently churned customers with special offers"
    ]
    
    for strategy in strategies:
        st.markdown(strategy)
    
    # ROI calculation
    st.subheader("Retention ROI Analysis")
    
    if hasattr(st.session_state, 'churn_model'):
        # Simulate retention campaign
        high_risk_customers = len(df_results[df_results['risk_level'] == 'High'])
        avg_customer_value = df['total_charges'].mean()
        
        # Assume 20% retention rate with intervention
        retained_customers = high_risk_customers * 0.2
        retention_value = retained_customers * avg_customer_value
        
        # Campaign costs (estimated)
        campaign_cost = high_risk_customers * 50  # $50 per customer contacted
        
        roi = ((retention_value - campaign_cost) / campaign_cost) * 100
        
        roi_metrics = pd.DataFrame({
            'Metric': ['High Risk Customers', 'Campaign Cost', 'Customers Retained', 'Revenue Saved', 'ROI'],
            'Value': [
                f"{high_risk_customers:,}",
                f"${campaign_cost:,.0f}",
                f"{retained_customers:.0f}",
                f"${retention_value:,.0f}",
                f"{roi:.1f}%"
            ]
        })
        
        st.dataframe(roi_metrics, use_container_width=True, hide_index=True)
    
    # Monthly churn trend (simulated)
    st.subheader("Churn Trend Analysis")
    
    months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    churn_rates = np.random.normal(churn_rate, 2, 12)
    churn_rates = np.clip(churn_rates, 5, 35)  # Keep realistic
    
    fig_trend = px.line(
        x=months,
        y=churn_rates,
        title="Monthly Churn Rate Trend",
        markers=True
    )
    fig_trend.update_layout(
        xaxis_title="Month",
        yaxis_title="Churn Rate (%)",
        template="plotly_white"
    )
    fig_trend.add_hline(y=churn_rate, line_dash="dash", line_color="red", 
                       annotation_text="Average")
    st.plotly_chart(fig_trend, use_container_width=True)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>Customer Churn Prediction | Built with Streamlit & Scikit-learn</p>
</div>
""", unsafe_allow_html=True)
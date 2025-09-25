import streamlit as st
import pandas as pd
import numpy as np
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import networkx as nx
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(
    page_title="Market Basket Analysis",
    page_icon="🛒",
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
    .rule-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 10px 0;
        border-left: 4px solid #28a745;
    }
    .high-confidence {
        border-left-color: #28a745;
    }
    .medium-confidence {
        border-left-color: #ffc107;
    }
    .low-confidence {
        border-left-color: #dc3545;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.title("🛒 Market Basket Analysis")
st.markdown("---")
st.markdown("Discover purchase patterns and product associations using association rule mining")

# Generate sample transaction data
@st.cache_data
def generate_transaction_data():
    np.random.seed(42)
    
    # Product catalog
    products = [
        'Milk', 'Bread', 'Eggs', 'Butter', 'Cheese', 'Yogurt', 'Apples', 'Bananas',
        'Oranges', 'Chicken', 'Beef', 'Fish', 'Rice', 'Pasta', 'Tomatoes', 'Onions',
        'Carrots', 'Potatoes', 'Lettuce', 'Spinach', 'Cereal', 'Coffee', 'Tea',
        'Sugar', 'Salt', 'Pepper', 'Olive Oil', 'Vinegar', 'Garlic', 'Ginger'
    ]
    
    # Generate transactions
    transactions = []
    for i in range(1000):
        # Random basket size (1-10 items)
        basket_size = np.random.poisson(4) + 1
        basket_size = min(basket_size, 10)
        
        # Create product associations
        transaction = []
        
        # High probability pairs
        if np.random.random() < 0.6:  # 60% chance
            if 'Milk' in products and np.random.random() < 0.8:
                transaction.append('Milk')
                if np.random.random() < 0.7:
                    transaction.append('Bread')
                if np.random.random() < 0.5:
                    transaction.append('Eggs')
        
        if np.random.random() < 0.4:  # 40% chance
            if 'Pasta' in products and np.random.random() < 0.8:
                transaction.append('Pasta')
                if np.random.random() < 0.6:
                    transaction.append('Tomatoes')
                if np.random.random() < 0.4:
                    transaction.append('Garlic')
        
        if np.random.random() < 0.3:  # 30% chance
            if 'Coffee' in products and np.random.random() < 0.8:
                transaction.append('Coffee')
                if np.random.random() < 0.5:
                    transaction.append('Sugar')
        
        # Fill remaining slots randomly
        remaining_slots = basket_size - len(transaction)
        if remaining_slots > 0:
            available_products = [p for p in products if p not in transaction]
            random_products = np.random.choice(
                available_products, 
                size=min(remaining_slots, len(available_products)), 
                replace=False
            )
            transaction.extend(random_products)
        
        transactions.append(transaction)
    
    return transactions

# Sidebar
st.sidebar.header("⚙️ Analysis Settings")

# Generate or load data
transactions = generate_transaction_data()

# Analysis parameters
min_support = st.sidebar.slider("Minimum Support", 0.01, 0.3, 0.05, 0.01)
min_confidence = st.sidebar.slider("Minimum Confidence", 0.1, 0.9, 0.5, 0.1)
min_lift = st.sidebar.slider("Minimum Lift", 1.0, 5.0, 1.2, 0.1)

# Convert transactions to DataFrame
te = TransactionEncoder()
te_ary = te.fit(transactions).transform(transactions)
df = pd.DataFrame(te_ary, columns=te.columns_)

# Main content
tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Overview", "🔍 Frequent Items", "📈 Association Rules", "🕸️ Network", "💡 Insights"])

with tab1:
    st.header("Market Basket Overview")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Transactions", len(transactions))
    
    with col2:
        st.metric("Unique Products", len(te.columns_))
    
    with col3:
        avg_basket_size = np.mean([len(t) for t in transactions])
        st.metric("Avg Basket Size", f"{avg_basket_size:.1f}")
    
    with col4:
        total_items = sum(len(t) for t in transactions)
        st.metric("Total Items Sold", total_items)
    
    # Transaction size distribution
    st.subheader("Transaction Size Distribution")
    
    basket_sizes = [len(t) for t in transactions]
    fig_sizes = px.histogram(
        x=basket_sizes,
        nbins=10,
        title="Distribution of Basket Sizes",
        labels={'x': 'Basket Size', 'y': 'Frequency'}
    )
    fig_sizes.update_layout(template="plotly_white")
    st.plotly_chart(fig_sizes, use_container_width=True)
    
    # Most popular products
    st.subheader("Most Popular Products")
    
    all_items = [item for transaction in transactions for item in transaction]
    item_counts = Counter(all_items)
    top_items = dict(item_counts.most_common(15))
    
    fig_popular = px.bar(
        x=list(top_items.keys()),
        y=list(top_items.values()),
        title="Top 15 Most Popular Products",
        labels={'x': 'Product', 'y': 'Frequency'}
    )
    fig_popular.update_layout(template="plotly_white", xaxis_tickangle=-45)
    st.plotly_chart(fig_popular, use_container_width=True)
    
    # Product support (% of transactions containing item)
    st.subheader("Product Support Analysis")
    
    product_support = df.mean().sort_values(ascending=False)
    
    fig_support = px.bar(
        x=product_support.index[:15],
        y=product_support.values[:15],
        title="Product Support (% of Transactions)",
        labels={'x': 'Product', 'y': 'Support'}
    )
    fig_support.update_layout(template="plotly_white", xaxis_tickangle=-45)
    st.plotly_chart(fig_support, use_container_width=True)
    
    # Sample transactions
    st.subheader("Sample Transactions")
    
    sample_transactions = pd.DataFrame({
        'Transaction ID': range(1, 11),
        'Items': [', '.join(transactions[i]) for i in range(10)]
    })
    
    st.dataframe(sample_transactions, use_container_width=True, hide_index=True)

with tab2:
    st.header("Frequent Itemsets")
    
    # Find frequent itemsets
    frequent_itemsets = apriori(df, min_support=min_support, use_colnames=True)
    
    if not frequent_itemsets.empty:
        # Display metrics
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Frequent Itemsets Found", len(frequent_itemsets))
        
        with col2:
            max_length = frequent_itemsets['itemsets'].apply(len).max()
            st.metric("Max Itemset Length", max_length)
        
        with col3:
            avg_support = frequent_itemsets['support'].mean()
            st.metric("Average Support", f"{avg_support:.3f}")
        
        # Itemset length distribution
        st.subheader("Itemset Length Distribution")
        
        itemset_lengths = frequent_itemsets['itemsets'].apply(len)
        fig_lengths = px.histogram(
            x=itemset_lengths,
            title="Distribution of Frequent Itemset Lengths",
            labels={'x': 'Itemset Length', 'y': 'Count'}
        )
        fig_lengths.update_layout(template="plotly_white")
        st.plotly_chart(fig_lengths, use_container_width=True)
        
        # Top frequent itemsets
        st.subheader("Top Frequent Itemsets")
        
        # Prepare data for display
        display_itemsets = frequent_itemsets.copy()
        display_itemsets['items'] = display_itemsets['itemsets'].apply(
            lambda x: ', '.join(list(x))
        )
        display_itemsets['length'] = display_itemsets['itemsets'].apply(len)
        
        # Filter and sort
        top_itemsets = display_itemsets.sort_values('support', ascending=False).head(20)
        
        st.dataframe(
            top_itemsets[['items', 'length', 'support']],
            use_container_width=True,
            hide_index=True
        )
        
        # Support by itemset length
        st.subheader("Support by Itemset Length")
        
        length_support = display_itemsets.groupby('length')['support'].mean().reset_index()
        
        fig_length_support = px.bar(
            length_support,
            x='length',
            y='support',
            title="Average Support by Itemset Length"
        )
        fig_length_support.update_layout(template="plotly_white")
        st.plotly_chart(fig_length_support, use_container_width=True)
        
    else:
        st.warning("No frequent itemsets found with the current minimum support threshold. Try lowering the minimum support.")

with tab3:
    st.header("Association Rules")
    
    if not frequent_itemsets.empty:
        # Generate association rules
        try:
            rules = association_rules(
                frequent_itemsets, 
                metric="confidence", 
                min_threshold=min_confidence
            )
            
            # Filter by lift
            rules = rules[rules['lift'] >= min_lift]
            
            if not rules.empty:
                # Display metrics
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Rules Found", len(rules))
                
                with col2:
                    avg_confidence = rules['confidence'].mean()
                    st.metric("Avg Confidence", f"{avg_confidence:.3f}")
                
                with col3:
                    avg_lift = rules['lift'].mean()
                    st.metric("Average Lift", f"{avg_lift:.2f}")
                
                with col4:
                    high_conf_rules = len(rules[rules['confidence'] >= 0.8])
                    st.metric("High Confidence Rules", high_conf_rules)
                
                # Top rules by confidence
                st.subheader("Top Association Rules")
                
                top_rules = rules.sort_values('confidence', ascending=False).head(10)
                
                for idx, rule in top_rules.iterrows():
                    antecedent = ', '.join(list(rule['antecedents']))
                    consequent = ', '.join(list(rule['consequents']))
                    
                    confidence_class = "high-confidence" if rule['confidence'] >= 0.8 else "medium-confidence" if rule['confidence'] >= 0.6 else "low-confidence"
                    
                    st.markdown(f"""
                    <div class="rule-card {confidence_class}">
                        <h4>If {antecedent} → Then {consequent}</h4>
                        <p><strong>Confidence:</strong> {rule['confidence']:.3f} | 
                           <strong>Support:</strong> {rule['support']:.3f} | 
                           <strong>Lift:</strong> {rule['lift']:.2f}</p>
                        <p><em>"{rule['confidence']:.1%} of customers who buy {antecedent} also buy {consequent}"</em></p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Rules visualization
                st.subheader("Rules Visualization")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    # Confidence vs Support
                    fig_conf_supp = px.scatter(
                        rules,
                        x='support',
                        y='confidence',
                        size='lift',
                        title="Confidence vs Support (size = lift)",
                        labels={'support': 'Support', 'confidence': 'Confidence'}
                    )
                    fig_conf_supp.update_layout(template="plotly_white")
                    st.plotly_chart(fig_conf_supp, use_container_width=True)
                
                with col2:
                    # Lift distribution
                    fig_lift = px.histogram(
                        rules,
                        x='lift',
                        title="Distribution of Lift Values",
                        labels={'lift': 'Lift', 'count': 'Number of Rules'}
                    )
                    fig_lift.update_layout(template="plotly_white")
                    st.plotly_chart(fig_lift, use_container_width=True)
                
                # Detailed rules table
                st.subheader("Detailed Rules Table")
                
                # Prepare display data
                display_rules = rules.copy()
                display_rules['antecedents_str'] = display_rules['antecedents'].apply(
                    lambda x: ', '.join(list(x))
                )
                display_rules['consequents_str'] = display_rules['consequents'].apply(
                    lambda x: ', '.join(list(x))
                )
                
                st.dataframe(
                    display_rules[['antecedents_str', 'consequents_str', 'support', 'confidence', 'lift']],
                    use_container_width=True,
                    hide_index=True
                )
                
                # Download rules
                csv = display_rules.to_csv(index=False)
                st.download_button(
                    label="Download Rules as CSV",
                    data=csv,
                    file_name="association_rules.csv",
                    mime="text/csv"
                )
                
            else:
                st.warning("No association rules found with the current thresholds. Try lowering the minimum confidence or lift.")
                
        except Exception as e:
            st.error(f"Error generating association rules: {str(e)}")
    else:
        st.warning("No frequent itemsets available. Please check the frequent itemsets tab first.")

with tab4:
    st.header("Association Network")
    
    if 'rules' in locals() and not rules.empty:
        st.subheader("Product Association Network")
        
        # Create network graph
        G = nx.DiGraph()
        
        # Add nodes and edges from rules
        for idx, rule in rules.head(20).iterrows():  # Use top 20 rules
            antecedent = ', '.join(list(rule['antecedents']))
            consequent = ', '.join(list(rule['consequents']))
            
            G.add_edge(antecedent, consequent, weight=rule['confidence'])
        
        if len(G.nodes()) > 0:
            # Get positions
            pos = nx.spring_layout(G, k=3, iterations=50)
            
            # Create edge traces
            edge_x = []
            edge_y = []
            for edge in G.edges():
                x0, y0 = pos[edge[0]]
                x1, y1 = pos[edge[1]]
                edge_x.extend([x0, x1, None])
                edge_y.extend([y0, y1, None])
            
            # Create node traces
            node_x = []
            node_y = []
            node_text = []
            node_size = []
            
            for node in G.nodes():
                x, y = pos[node]
                node_x.append(x)
                node_y.append(y)
                node_text.append(node)
                # Size based on degree
                node_size.append(G.degree(node) * 10 + 20)
            
            # Create the plot
            fig = go.Figure()
            
            # Add edges
            fig.add_trace(go.Scatter(
                x=edge_x, y=edge_y,
                line=dict(width=2, color='#888'),
                hoverinfo='none',
                mode='lines'
            ))
            
            # Add nodes
            fig.add_trace(go.Scatter(
                x=node_x, y=node_y,
                mode='markers+text',
                hoverinfo='text',
                text=node_text,
                textposition="middle center",
                marker=dict(
                    size=node_size,
                    color='#667eea',
                    line=dict(width=2, color='white')
                )
            ))
            
            fig.update_layout(
                title="Product Association Network",
                titlefont_size=16,
                showlegend=False,
                hovermode='closest',
                margin=dict(b=20,l=5,r=5,t=40),
                annotations=[ dict(
                    text="Node size represents the number of connections",
                    showarrow=False,
                    xref="paper", yref="paper",
                    x=0.005, y=-0.002,
                    xanchor="left", yanchor="bottom",
                    font=dict(color="#666", size=12)
                )],
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                template="plotly_white"
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Network statistics
            st.subheader("Network Statistics")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Nodes", len(G.nodes()))
            
            with col2:
                st.metric("Edges", len(G.edges()))
            
            with col3:
                if len(G.nodes()) > 0:
                    avg_degree = sum(dict(G.degree()).values()) / len(G.nodes())
                    st.metric("Avg Degree", f"{avg_degree:.2f}")
        
        else:
            st.info("No network data available. Please generate association rules first.")
    
    else:
        st.info("No association rules available. Please generate rules first.")

with tab5:
    st.header("Business Insights")
    
    # Generate insights from the analysis
    if 'rules' in locals() and not rules.empty:
        st.subheader("Key Insights")
        
        # Top rule
        top_rule = rules.sort_values('confidence', ascending=False).iloc[0]
        top_antecedent = ', '.join(list(top_rule['antecedents']))
        top_consequent = ', '.join(list(top_rule['consequents']))
        
        insights = [
            f"🎯 **Strongest Association**: Customers who buy {top_antecedent} have a {top_rule['confidence']:.1%} chance of also buying {top_consequent}",
            f"📊 **Total Rules Discovered**: {len(rules)} association rules meet your criteria",
            f"⬆️ **Highest Lift**: {rules['lift'].max():.2f} (indicates {rules['lift'].max():.1f}x more likely than random)",
            f"🔄 **Cross-selling Opportunities**: {len(rules[rules['confidence'] >= 0.7])} rules with 70%+ confidence"
        ]
        
        for insight in insights:
            st.markdown(insight)
        
        # Recommendation strategies
        st.subheader("Recommended Strategies")
        
        strategies = [
            "🛍️ **Product Bundling**: Create bundles based on high-confidence rules",
            "📍 **Store Layout**: Place frequently associated items near each other",
            "🎯 **Targeted Promotions**: Offer discounts on consequent items to customers buying antecedent items",
            "📱 **Recommendation Engine**: Implement 'customers who bought X also bought Y' features",
            "📈 **Inventory Management**: Stock associated items in similar quantities"
        ]
        
        for strategy in strategies:
            st.markdown(strategy)
        
        # Market basket insights by category
        st.subheader("Category Analysis")
        
        # Group products by common categories (simplified)
        category_mapping = {
            'dairy': ['Milk', 'Cheese', 'Butter', 'Yogurt'],
            'produce': ['Apples', 'Bananas', 'Oranges', 'Tomatoes', 'Onions', 'Carrots', 'Potatoes', 'Lettuce', 'Spinach'],
            'meat': ['Chicken', 'Beef', 'Fish'],
            'pantry': ['Rice', 'Pasta', 'Cereal', 'Coffee', 'Tea', 'Sugar', 'Salt', 'Pepper', 'Olive Oil', 'Vinegar'],
            'other': ['Bread', 'Eggs', 'Garlic', 'Ginger']
        }
        
        # Analyze cross-category associations
        cross_category_rules = []
        for idx, rule in rules.iterrows():
            antecedent_cats = set()
            consequent_cats = set()
            
            for item in rule['antecedents']:
                for cat, items in category_mapping.items():
                    if item in items:
                        antecedent_cats.add(cat)
            
            for item in rule['consequents']:
                for cat, items in category_mapping.items():
                    if item in items:
                        consequent_cats.add(cat)
            
            if antecedent_cats and consequent_cats and antecedent_cats != consequent_cats:
                cross_category_rules.append({
                    'antecedent_categories': list(antecedent_cats),
                    'consequent_categories': list(consequent_cats),
                    'confidence': rule['confidence']
                })
        
        if cross_category_rules:
            st.write(f"**Cross-Category Associations**: {len(cross_category_rules)} rules span multiple product categories")
            
            # Show top cross-category rule
            top_cross = max(cross_category_rules, key=lambda x: x['confidence'])
            st.write(f"**Top Cross-Category Rule**: {' & '.join(top_cross['antecedent_categories'])} → {' & '.join(top_cross['consequent_categories'])} ({top_cross['confidence']:.1%} confidence)")
    
    else:
        st.info("Generate association rules to see business insights.")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>Market Basket Analysis | Built with Streamlit & mlxtend</p>
</div>
""", unsafe_allow_html=True)
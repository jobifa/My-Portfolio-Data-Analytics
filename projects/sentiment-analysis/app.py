import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from collections import Counter
import seaborn as sns

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

# Set page config
st.set_page_config(
    page_title="Sentiment Analysis Tool",
    page_icon="😊",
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
    .sentiment-positive {
        background-color: #d4edda;
        color: #155724;
        padding: 10px;
        border-radius: 5px;
        border-left: 4px solid #28a745;
    }
    .sentiment-negative {
        background-color: #f8d7da;
        color: #721c24;
        padding: 10px;
        border-radius: 5px;
        border-left: 4px solid #dc3545;
    }
    .sentiment-neutral {
        background-color: #fff3cd;
        color: #856404;
        padding: 10px;
        border-radius: 5px;
        border-left: 4px solid #ffc107;
    }
</style>
""", unsafe_allow_html=True)

# Title and description
st.title("😊 Social Media Sentiment Analysis")
st.markdown("---")
st.markdown("""
This tool analyzes sentiment from social media posts, reviews, and text data using machine learning.
Upload your data or try the demo to see sentiment analysis in action.
""")

# Initialize session state
if 'sample_data' not in st.session_state:
    st.session_state.sample_data = None
if 'model' not in st.session_state:
    st.session_state.model = None
if 'vectorizer' not in st.session_state:
    st.session_state.vectorizer = None

# Text preprocessing functions
def preprocess_text(text):
    """Clean and preprocess text data"""
    # Convert to lowercase
    text = text.lower()
    
    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Remove extra whitespaces
    text = ' '.join(text.split())
    
    # Tokenize
    tokens = word_tokenize(text)
    
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [token for token in tokens if token not in stop_words and len(token) > 2]
    
    # Lemmatize
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(token) for token in tokens]
    
    return ' '.join(tokens)

# Generate sample data
@st.cache_data
def generate_sample_data():
    """Generate sample social media data for demonstration"""
    
    # Sample tweets/posts with labels
    positive_texts = [
        "I absolutely love this product! It's amazing and works perfectly.",
        "Great customer service and fast delivery. Highly recommend!",
        "This is the best purchase I've made this year. So happy!",
        "Excellent quality and great value for money. Five stars!",
        "Outstanding service and friendly staff. Will definitely come back!",
        "Amazing experience! Everything was perfect from start to finish.",
        "Love the new features! This app is getting better and better.",
        "Fantastic product! Exceeded all my expectations.",
        "Great job team! This is exactly what I was looking for.",
        "Wonderful service! Thank you for making my day better.",
        "This product is incredible! I'm so impressed with the quality.",
        "Perfect! Works exactly as described. Very satisfied customer.",
        "Awesome quality and fast shipping. Definitely recommended!",
        "Best company ever! Always delivers on promises.",
        "Love it! This has made my life so much easier and better."
    ]
    
    negative_texts = [
        "This product is terrible. Complete waste of money.",
        "Worst customer service ever. Very disappointed.",
        "Poor quality and overpriced. Don't waste your time.",
        "Completely broken on arrival. Terrible experience.",
        "Slow delivery and damaged packaging. Not happy at all.",
        "This doesn't work as advertised. Very frustrating.",
        "Terrible app! Crashes constantly and is very slow.",
        "Awful experience! Will never buy from here again.",
        "Poor quality control. This is completely unacceptable.",
        "Disappointed with the service. Expected much better.",
        "This is useless! Nothing but problems from day one.",
        "Horrible experience! Wasted my time and money.",
        "Defective product and no customer support. Avoid!",
        "Very poor quality. This fell apart immediately.",
        "Disappointing service and rude staff. Not recommended."
    ]
    
    neutral_texts = [
        "This product is okay. Nothing special but it works.",
        "Average quality for the price. Could be better.",
        "It's fine. Does what it's supposed to do.",
        "Not bad, but not great either. Just okay.",
        "Standard product. Nothing to complain about.",
        "It works as expected. Nothing more, nothing less.",
        "Average service. Could be improved but acceptable.",
        "Normal quality. What you'd expect for this price.",
        "It's alright. Not the best but not the worst.",
        "Decent product. Meets basic requirements.",
        "Ordinary experience. Nothing stood out particularly.",
        "Fair quality. Gets the job done adequately.",
        "Reasonable service. Met expectations but didn't exceed them.",
        "Standard delivery time. Product as described.",
        "Adequate functionality. Works for basic needs."
    ]
    
    # Create dataset
    texts = positive_texts + negative_texts + neutral_texts
    sentiments = ['positive'] * len(positive_texts) + ['negative'] * len(negative_texts) + ['neutral'] * len(neutral_texts)
    
    # Add some social media metadata
    platforms = np.random.choice(['Twitter', 'Facebook', 'Instagram', 'LinkedIn', 'TikTok'], len(texts))
    timestamps = pd.date_range(start='2023-01-01', periods=len(texts), freq='D')
    likes = np.random.randint(0, 1000, len(texts))
    shares = np.random.randint(0, 100, len(texts))
    
    return pd.DataFrame({
        'text': texts,
        'sentiment': sentiments,
        'platform': platforms,
        'timestamp': timestamps,
        'likes': likes,
        'shares': shares
    })

# Sidebar for controls
st.sidebar.header("🔧 Analysis Controls")

# Data input options
data_option = st.sidebar.selectbox(
    "Choose Data Source",
    ["Use Sample Data", "Upload CSV File", "Enter Custom Text"]
)

# Load or generate data
if data_option == "Use Sample Data":
    if st.session_state.sample_data is None:
        st.session_state.sample_data = generate_sample_data()
    df = st.session_state.sample_data
    
elif data_option == "Upload CSV File":
    uploaded_file = st.sidebar.file_uploader("Upload CSV", type=['csv'])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        st.warning("Please upload a CSV file")
        st.stop()
        
elif data_option == "Enter Custom Text":
    custom_text = st.sidebar.text_area("Enter text to analyze:", height=150)
    if custom_text:
        df = pd.DataFrame({
            'text': [custom_text],
            'sentiment': ['unknown'],
            'platform': ['Custom'],
            'timestamp': [pd.Timestamp.now()],
            'likes': [0],
            'shares': [0]
        })
    else:
        st.warning("Please enter some text to analyze")
        st.stop()

# Model selection
model_option = st.sidebar.selectbox(
    "Choose Model",
    ["Logistic Regression", "Naive Bayes", "Random Forest"]
)

# Main content tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Overview", "🤖 Model Training", "🔍 Analysis", "☁️ Word Cloud", "📈 Insights"])

with tab1:
    st.header("Data Overview")
    
    # Display basic statistics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Posts", len(df))
    
    with col2:
        if 'sentiment' in df.columns:
            positive_count = (df['sentiment'] == 'positive').sum()
            st.metric("Positive Posts", positive_count)
        else:
            st.metric("Positive Posts", "N/A")
    
    with col3:
        if 'sentiment' in df.columns:
            negative_count = (df['sentiment'] == 'negative').sum()
            st.metric("Negative Posts", negative_count)
        else:
            st.metric("Negative Posts", "N/A")
    
    with col4:
        if 'sentiment' in df.columns:
            neutral_count = (df['sentiment'] == 'neutral').sum()
            st.metric("Neutral Posts", neutral_count)
        else:
            st.metric("Neutral Posts", "N/A")
    
    # Sentiment distribution
    if 'sentiment' in df.columns and df['sentiment'].nunique() > 1:
        st.subheader("Sentiment Distribution")
        
        sentiment_counts = df['sentiment'].value_counts()
        
        fig_pie = px.pie(
            values=sentiment_counts.values,
            names=sentiment_counts.index,
            title="Sentiment Distribution",
            color_discrete_map={
                'positive': '#28a745',
                'negative': '#dc3545',
                'neutral': '#ffc107'
            }
        )
        fig_pie.update_layout(template="plotly_white")
        st.plotly_chart(fig_pie, use_container_width=True)
    
    # Platform distribution (if available)
    if 'platform' in df.columns:
        st.subheader("Platform Distribution")
        
        platform_counts = df['platform'].value_counts()
        
        fig_platform = px.bar(
            x=platform_counts.index,
            y=platform_counts.values,
            title="Posts by Platform",
            color_discrete_sequence=['#667eea']
        )
        fig_platform.update_layout(template="plotly_white")
        st.plotly_chart(fig_platform, use_container_width=True)
    
    # Sample data preview
    st.subheader("Data Preview")
    st.dataframe(df.head(10), use_container_width=True)

with tab2:
    st.header("Model Training & Evaluation")
    
    if 'sentiment' in df.columns and df['sentiment'].nunique() > 1:
        # Preprocess the data
        with st.spinner("Preprocessing text data..."):
            df['processed_text'] = df['text'].apply(preprocess_text)
        
        # Train model
        if st.button("Train Model"):
            with st.spinner("Training model..."):
                # Vectorize text
                vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
                X = vectorizer.fit_transform(df['processed_text'])
                y = df['sentiment']
                
                # Split data
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.2, random_state=42, stratify=y
                )
                
                # Train selected model
                if model_option == "Logistic Regression":
                    model = LogisticRegression(random_state=42, max_iter=1000)
                elif model_option == "Naive Bayes":
                    model = MultinomialNB()
                else:  # Random Forest
                    model = RandomForestClassifier(n_estimators=100, random_state=42)
                
                model.fit(X_train, y_train)
                
                # Make predictions
                y_pred = model.predict(X_test)
                
                # Store in session state
                st.session_state.model = model
                st.session_state.vectorizer = vectorizer
                
                # Display results
                accuracy = accuracy_score(y_test, y_pred)
                st.success(f"Model trained successfully! Accuracy: {accuracy:.3f}")
                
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
    
    else:
        st.info("Model training requires labeled data with sentiment column.")

with tab3:
    st.header("Sentiment Analysis")
    
    if st.session_state.model is not None and st.session_state.vectorizer is not None:
        # Analyze all texts
        processed_texts = df['text'].apply(preprocess_text)
        X_all = st.session_state.vectorizer.transform(processed_texts)
        predictions = st.session_state.model.predict(X_all)
        probabilities = st.session_state.model.predict_proba(X_all)
        
        # Add predictions to dataframe
        df_results = df.copy()
        df_results['predicted_sentiment'] = predictions
        
        # Get confidence scores
        max_probs = np.max(probabilities, axis=1)
        df_results['confidence'] = max_probs
        
        # Display results
        st.subheader("Analysis Results")
        
        # Filter by sentiment
        sentiment_filter = st.selectbox(
            "Filter by Predicted Sentiment",
            ["All", "positive", "negative", "neutral"]
        )
        
        if sentiment_filter != "All":
            filtered_results = df_results[df_results['predicted_sentiment'] == sentiment_filter]
        else:
            filtered_results = df_results
        
        # Display filtered results
        for idx, row in filtered_results.head(10).iterrows():
            sentiment = row['predicted_sentiment']
            confidence = row['confidence']
            text = row['text']
            
            if sentiment == 'positive':
                st.markdown(f"""
                <div class="sentiment-positive">
                    <strong>Positive</strong> (Confidence: {confidence:.2f})<br>
                    "{text}"
                </div>
                """, unsafe_allow_html=True)
            elif sentiment == 'negative':
                st.markdown(f"""
                <div class="sentiment-negative">
                    <strong>Negative</strong> (Confidence: {confidence:.2f})<br>
                    "{text}"
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="sentiment-neutral">
                    <strong>Neutral</strong> (Confidence: {confidence:.2f})<br>
                    "{text}"
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
        
        # Prediction distribution
        st.subheader("Prediction Distribution")
        
        pred_counts = pd.Series(predictions).value_counts()
        
        fig_pred = px.bar(
            x=pred_counts.index,
            y=pred_counts.values,
            title="Predicted Sentiment Distribution",
            color=pred_counts.index,
            color_discrete_map={
                'positive': '#28a745',
                'negative': '#dc3545',
                'neutral': '#ffc107'
            }
        )
        fig_pred.update_layout(template="plotly_white")
        st.plotly_chart(fig_pred, use_container_width=True)
        
        # Download results
        csv = df_results.to_csv(index=False)
        st.download_button(
            label="Download Results as CSV",
            data=csv,
            file_name="sentiment_analysis_results.csv",
            mime="text/csv"
        )
    
    else:
        st.info("Please train a model first to perform sentiment analysis.")

with tab4:
    st.header("Word Cloud Analysis")
    
    if len(df) > 0:
        # Create word clouds for each sentiment
        if 'sentiment' in df.columns:
            sentiments = df['sentiment'].unique()
            
            for sentiment in sentiments:
                if sentiment != 'unknown':
                    st.subheader(f"{sentiment.title()} Word Cloud")
                    
                    # Get texts for this sentiment
                    sentiment_texts = df[df['sentiment'] == sentiment]['text'].tolist()
                    all_text = ' '.join(sentiment_texts)
                    
                    # Preprocess text
                    processed_text = preprocess_text(all_text)
                    
                    if processed_text:
                        # Generate word cloud
                        wordcloud = WordCloud(
                            width=800, 
                            height=400, 
                            background_color='white',
                            colormap='viridis' if sentiment == 'positive' else 'Reds' if sentiment == 'negative' else 'Oranges'
                        ).generate(processed_text)
                        
                        # Display word cloud
                        fig, ax = plt.subplots(figsize=(10, 5))
                        ax.imshow(wordcloud, interpolation='bilinear')
                        ax.axis('off')
                        st.pyplot(fig)
        
        # Overall word cloud
        st.subheader("Overall Word Cloud")
        all_text = ' '.join(df['text'].tolist())
        processed_text = preprocess_text(all_text)
        
        if processed_text:
            wordcloud = WordCloud(
                width=800, 
                height=400, 
                background_color='white',
                colormap='viridis'
            ).generate(processed_text)
            
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.imshow(wordcloud, interpolation='bilinear')
            ax.axis('off')
            st.pyplot(fig)
        
        # Most common words
        st.subheader("Most Common Words")
        
        words = processed_text.split()
        word_counts = Counter(words)
        common_words = word_counts.most_common(20)
        
        if common_words:
            words_df = pd.DataFrame(common_words, columns=['Word', 'Frequency'])
            
            fig_words = px.bar(
                words_df.head(10),
                x='Frequency',
                y='Word',
                orientation='h',
                title="Top 10 Most Common Words",
                color_discrete_sequence=['#667eea']
            )
            fig_words.update_layout(template="plotly_white")
            st.plotly_chart(fig_words, use_container_width=True)

with tab5:
    st.header("Insights & Trends")
    
    if 'timestamp' in df.columns:
        # Sentiment over time
        st.subheader("Sentiment Trends Over Time")
        
        # Group by date and sentiment
        df['date'] = pd.to_datetime(df['timestamp']).dt.date
        daily_sentiment = df.groupby(['date', 'sentiment']).size().reset_index(name='count')
        
        fig_trend = px.line(
            daily_sentiment,
            x='date',
            y='count',
            color='sentiment',
            title="Sentiment Trends Over Time",
            color_discrete_map={
                'positive': '#28a745',
                'negative': '#dc3545',
                'neutral': '#ffc107'
            }
        )
        fig_trend.update_layout(template="plotly_white")
        st.plotly_chart(fig_trend, use_container_width=True)
    
    # Engagement analysis
    if 'likes' in df.columns and 'shares' in df.columns:
        st.subheader("Engagement Analysis")
        
        # Sentiment vs engagement
        col1, col2 = st.columns(2)
        
        with col1:
            fig_likes = px.box(
                df,
                x='sentiment',
                y='likes',
                title="Likes by Sentiment",
                color='sentiment',
                color_discrete_map={
                    'positive': '#28a745',
                    'negative': '#dc3545',
                    'neutral': '#ffc107'
                }
            )
            fig_likes.update_layout(template="plotly_white")
            st.plotly_chart(fig_likes, use_container_width=True)
        
        with col2:
            fig_shares = px.box(
                df,
                x='sentiment',
                y='shares',
                title="Shares by Sentiment",
                color='sentiment',
                color_discrete_map={
                    'positive': '#28a745',
                    'negative': '#dc3545',
                    'neutral': '#ffc107'
                }
            )
            fig_shares.update_layout(template="plotly_white")
            st.plotly_chart(fig_shares, use_container_width=True)
    
    # Summary insights
    st.subheader("Key Insights")
    
    insights = []
    
    if 'sentiment' in df.columns:
        sentiment_counts = df['sentiment'].value_counts()
        dominant_sentiment = sentiment_counts.index[0]
        dominant_percentage = (sentiment_counts.iloc[0] / len(df)) * 100
        
        insights.append(f"• **Dominant Sentiment**: {dominant_sentiment.title()} ({dominant_percentage:.1f}% of posts)")
        
        if 'likes' in df.columns:
            avg_likes_by_sentiment = df.groupby('sentiment')['likes'].mean()
            most_liked_sentiment = avg_likes_by_sentiment.idxmax()
            insights.append(f"• **Most Engaging Sentiment**: {most_liked_sentiment.title()} posts get the most likes on average")
        
        if len(sentiment_counts) > 1:
            ratio = sentiment_counts.iloc[0] / sentiment_counts.iloc[1]
            insights.append(f"• **Sentiment Ratio**: {ratio:.1f}:1 ratio between top two sentiments")
    
    for insight in insights:
        st.markdown(insight)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>Sentiment Analysis Tool | Built with Streamlit, NLTK & Scikit-learn</p>
</div>
""", unsafe_allow_html=True)
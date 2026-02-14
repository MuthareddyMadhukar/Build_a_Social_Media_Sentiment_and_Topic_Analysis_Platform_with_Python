import streamlit as st
import pandas as pd
import json
import os
import streamlit.components.v1 as components

st.set_page_config(page_title="Twitter Sentiment & Topic Analysis", layout="wide")

st.title("Social Media Sentiment & Topic Analysis Dashboard")

# Paths
METRICS_PATH = 'output/sentiment_metrics.json'
TOPICS_PATH = 'output/topics.json'
VIS_PATH = 'output/lda_visualization.html'
DATA_PATH = 'data/Tweets.csv'
PRED_PATH = 'output/sentiment_predictions.csv'

# Load Data
try:
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        st.header("Dataset Overview")
        st.write(df.head())
        st.write(f"Total Tweets: {len(df)}")
        
        # Sentiment Distribution
        st.subheader("Sentiment Distribution (Ground Truth)")
        sentiment_counts = df['airline_sentiment'].value_counts()
        st.bar_chart(sentiment_counts)
    else:
        st.warning("Dataset not found.")
except Exception as e:
    st.error(f"Error loading data: {e}")

# Sentiment Metrics
st.header("Sentiment Analysis Results")
if os.path.exists(METRICS_PATH):
    with open(METRICS_PATH, 'r') as f:
        metrics = json.load(f)
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", f"{metrics['accuracy']:.4f}")
    col2.metric("Precision", f"{metrics['precision_macro']:.4f}")
    col3.metric("Recall", f"{metrics['recall_macro']:.4f}")
    col4.metric("F1 Score", f"{metrics['f1_score_macro']:.4f}")
else:
    st.info("Sentiment metrics not found. Please run the training pipeline.")

# Topic Modeling
st.header("Topic Modeling Results")

if os.path.exists(TOPICS_PATH):
    with open(TOPICS_PATH, 'r') as f:
        topics = json.load(f)
    
    st.subheader("Top Words per Topic")
    cols = st.columns(len(topics))
    for idx, (topic, words) in enumerate(topics.items()):
        with cols[idx]:
            st.write(f"**{topic}**")
            st.write(", ".join(words))
else:
    st.info("Topics not found.")

if os.path.exists(VIS_PATH):
    st.subheader("Interactive Topic Visualization")
    with open(VIS_PATH, 'r') as f:
        html_string = f.read()
    components.html(html_string, height=800, scrolling=True)
else:
    st.info("Visualization not found.")

if os.path.exists(PRED_PATH):
    st.header("Model Predictions (Test Set)")
    preds = pd.read_csv(PRED_PATH)
    st.write(preds.head())

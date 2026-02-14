#!/bin/bash
set -e

echo "Starting pipeline..."

echo "Running preprocessing..."
python src/preprocess.py

echo "Running sentiment model training..."
python src/sentiment_model.py

echo "Running topic modeling..."
python src/topic_model.py

echo "Pipeline complete. Starting Streamlit app..."
exec streamlit run app.py --server.port=8501 --server.address=0.0.0.0

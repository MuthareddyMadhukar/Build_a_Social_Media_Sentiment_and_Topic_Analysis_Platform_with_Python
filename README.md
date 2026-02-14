# Social Media Sentiment & Topic Analysis Platform

This project implements a comprehensive NLP pipeline for analyzing social media data (tweets). It includes preprocessing, sentiment analysis, and topic modeling, visualized through an interactive Streamlit dashboard.

## Features
- **Data Preprocessing**: Cleans raw text data (removes URLs, mentions, punctuation, stopwords) and performs lemmatization.
- **Sentiment Analysis**: Trains a Logistic Regression model to classify tweets as positive, negative, or neutral.
- **Topic Modeling**: Uses Latent Dirichlet Allocation (LDA) to identify underlying topics in the tweets.
- **Interactive Dashboard**: A Streamlit app to visualize dataset statistics, sentiment distribution, and explore topics.
- **Automated Pipeline**: The Docker container automatically runs the entire pipeline on startup.

## Project Structure
```
.
├── app.py                 # Streamlit dashboard application
├── data/
│   └── Tweets.csv         # Input dataset
├── Dockerfile             # Docker configuration
├── docker-compose.yml     # Docker Compose services
├── entrypoint.sh          # Pipeline orchestration script
├── output/                # Generated artifacts (models, metrics, visualizations)
├── requirements.txt       # Python dependencies
└── src/
    ├── preprocess.py      # Data cleaning script
    ├── sentiment_model.py # Sentiment analysis training script
    └── topic_model.py     # Topic modeling script
```

## How to Run
The entire application is containerized for easy deployment.

### Prerequisites
- Docker
- Docker Compose

### Steps
1.  **Clone the repository** (if applicable) or navigate to the project directory.
2.  **Start the application**:
    ```bash
    docker-compose up --build
    ```
    This command will:
    -   Build the Docker image.
    -   Install all dependencies.
    -   Run the preprocessing pipeline.
    -   Train the sentiment and topic models.
    -   Start the Streamlit server.

3.  **Access the Dashboard**:
    Open your browser and verify the application is running at:
    [http://localhost:8501](http://localhost:8501)

## Development
-   **Manual Execution**: You can run individual scripts locally if you have Python installed:
    ```bash
    pip install -r requirements.txt
    python src/preprocess.py
    python src/sentiment_model.py
    python src/topic_model.py
    streamlit run app.py
    ```

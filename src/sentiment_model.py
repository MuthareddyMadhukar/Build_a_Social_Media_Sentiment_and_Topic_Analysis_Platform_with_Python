import pandas as pd
import pickle
import json
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def main():
    data_path = 'output/preprocessed_data.csv'
    
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found. Run preprocess.py first.")
        return

    print("Loading data...")
    df = pd.read_csv(data_path)
    
    # Check for NaN in cleaned_text and drop them
    df = df.dropna(subset=['cleaned_text'])
    
    X = df['cleaned_text']
    y = df['airline_sentiment']
    
    # Train test split
    print("Splitting data...")
    X_train, X_test, y_train, y_test_indices = train_test_split(X, df.index, test_size=0.2, random_state=42)
    y_train = df.loc[X_train.index, 'airline_sentiment']
    y_test = df.loc[y_test_indices, 'airline_sentiment']
    
    # Vectorization
    print("Vectorizing...")
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    # Model Training
    print("Training model...")
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vec, y_train)
    
    # Evaluation
    print("Evaluating...")
    y_pred = model.predict(X_test_vec)
    
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(y_test, y_pred, average='macro'),
        "recall_macro": recall_score(y_test, y_pred, average='macro'),
        "f1_score_macro": f1_score(y_test, y_pred, average='macro')
    }
    
    # Save artifacts
    print("Saving artifacts...")
    os.makedirs('output', exist_ok=True)
    
    with open('output/tfidf_vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)
        
    with open('output/sentiment_model.pkl', 'wb') as f:
        pickle.dump(model, f)
        
    with open('output/sentiment_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=4)
        
    # Save predictions
    predictions_df = pd.DataFrame({
        'tweet_id': df.loc[y_test_indices, 'tweet_id'],
        'predicted_sentiment': y_pred
    })
    predictions_df.to_csv('output/sentiment_predictions.csv', index=False)
    
    print("Sentiment analysis complete.")

if __name__ == "__main__":
    main()

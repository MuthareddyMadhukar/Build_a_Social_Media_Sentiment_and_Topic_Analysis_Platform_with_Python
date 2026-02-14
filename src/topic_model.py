import pandas as pd
import pickle
import json
import os
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import pyLDAvis
import pyLDAvis.lda_model

def main():
    data_path = 'output/preprocessed_data.csv'
    
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found. Run preprocess.py first.")
        return

    print("Loading data...")
    df = pd.read_csv(data_path)
    df = df.dropna(subset=['cleaned_text'])
    
    X = df['cleaned_text']
    
    # Vectorization for LDA (CountVectorizer is usually preferred over TF-IDF)
    print("Vectorizing...")
    vectorizer = CountVectorizer(max_features=2500, stop_words='english')
    X_vec = vectorizer.fit_transform(X)
    
    # LDA Model
    print("Training LDA model...")
    lda_model = LatentDirichletAllocation(n_components=5, random_state=42)
    lda_model.fit(X_vec)
    
    # Save artifacts
    print("Saving artifacts...")
    os.makedirs('output', exist_ok=True)
    
    with open('output/lda_model.pkl', 'wb') as f:
        pickle.dump(lda_model, f)
        
    # Extract topics
    feature_names = vectorizer.get_feature_names_out()
    topics = {}
    for topic_idx, topic in enumerate(lda_model.components_):
        top_features_ind = topic.argsort()[:-11:-1]
        top_features = [feature_names[i] for i in top_features_ind]
        topics[f"topic_{topic_idx}"] = top_features
        
    with open('output/topics.json', 'w') as f:
        json.dump(topics, f, indent=4)
        
    # Visualization
    print("Generating visualization...")
    # Monkey patch for compatibility with newer sklearn and older pyLDAvis behavior
    if not hasattr(vectorizer, 'get_feature_names'):
        vectorizer.get_feature_names = vectorizer.get_feature_names_out
        
    panel = pyLDAvis.lda_model.prepare(lda_model, X_vec, vectorizer, mds='tsne')
    pyLDAvis.save_html(panel, 'output/lda_visualization.html')
    
    print("Topic modeling complete.")

if __name__ == "__main__":
    main()

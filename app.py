import streamlit as st
import pandas as pd
import joblib
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

st.set_page_config(page_title="Applied AI Startup Finder", layout="wide")

# Load Resources
@st.cache_resource
def load_assets():
    # Ensure these files exist in the same directory
    df = pd.read_csv('cleaned_yc_data.csv')
    model = joblib.load('sector_classifier.pkl')
    
    # Initialize and fit the vectorizer for similarity calculations
    tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
    matrix = tfidf.fit_transform(df['long_description'])
    return df, model, tfidf, matrix

df, model, tfidf, matrix = load_assets()

# UI Setup
st.title("Founders Intelligence Dashboard")
user_input = st.text_area("Enter your startup description:", height=150)

if st.button("Analyze Competitors"):
    if user_input:
        # Stage 1: Classification (The Gatekeeper)
        predicted_sector = model.predict([user_input])[0]
        st.info(f"**Target Sector Identified:** {predicted_sector}")
        
        # Stage 2: Filter Database to the predicted sector
        sector_indices = df[df['primary_sector'] == predicted_sector].index
        sector_matrix = matrix[sector_indices]
        
        # Stage 3: Similarity Search within that sector
        user_vec = tfidf.transform([user_input])
        similarities = cosine_similarity(user_vec, sector_matrix).flatten()
        
        # Get Top 5 results
        top_local_indices = similarities.argsort()[-5:][::-1]
        top_global_indices = sector_indices[top_local_indices]
        
        # Display Results
        st.subheader("Top Matches")
        for idx in top_global_indices:
            comp = df.iloc[idx]
            with st.expander(f"{comp['company_name']}"):
                st.write(comp['long_description'])
                st.caption(f"Batch: {comp['batch']} | Status: {comp['status']}")
    else:
        st.warning("Please provide a description first.")
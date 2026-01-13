import streamlit as st
import joblib
import re
import string
import nltk
from nltk.corpus import stopwords
import nltk
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

model = joblib.load("sentiment_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")
stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()
    text = re.sub(f"[{string.punctuation}]", "", text)
    words = [w for w in text.split() if w not in stop_words]
    return " ".join(words)
st.title("🍽️ Amazon Food Review Sentiment Analysis")
st.write("Enter a food review below to analyze sentiment.")
review = st.text_area("✍️ Enter Review", height=150)
if st.button("Analyze Sentiment"):
    if review.strip() == "":
        st.warning("Please enter a review.")
    else:
        clean_review = clean_text(review)
        vectorized = tfidf.transform([clean_review])
        prob = model.predict_proba(vectorized)[0][1]

        if prob > 0.6:
            st.success(f"Positive Review 😊 (Confidence: {prob:.2f})")
        else:
            st.error(f"Negative Review 😞 (Confidence: {1-prob:.2f})")

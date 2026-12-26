import streamlit as st
import joblib

from preprocessing import clean_tweet

# Load saved model and vectorizer
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# Page design
st.set_page_config(
    page_title="Twitter Sentiment Analysis",
    page_icon="🐦"
)

st.title("🐦 Twitter Sentiment Analyzer")
st.write("Analyze the sentiment of your tweets using Machine Learning.")

# User input
tweet = st.text_area("Enter your tweet:")

if st.button("Analyze Sentiment"):

    if tweet.strip():

        cleaned_tweet = clean_tweet(tweet)
        tweet_vector = vectorizer.transform([cleaned_tweet])
        prediction = model.predict(tweet_vector)[0]
        st.write("Original Tweet:", tweet)
        st.write("Cleaned Tweet:", cleaned_tweet)
        st.write("Model Prediction:", prediction)
        st.write("Class Probabilities:", model.predict_proba(tweet_vector))
        st.write("Model Classes:", model.classes_)

        st.subheader("Prediction Result")
        st.success(f"Sentiment: {prediction}")

    else:
        st.warning("Please enter a tweet.")

st.divider()
st.caption("Built with Python, Machine Learning and Streamlit.")

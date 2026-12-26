import joblib

model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

texts = [
    "I love this update",
    "This is amazing",
    "I am very happy",
    "This is terrible",
    "The app is available today"
]

for text in texts:
    features = vectorizer.transform([text])
    print(text, ":", model.predict(features)[0])
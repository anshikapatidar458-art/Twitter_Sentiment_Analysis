

1. Project Overview

Social Media Sentiment Analysis is a Machine Learning project that analyses text and identifies its sentiment as Positive, Negative, or Neutral.

The project uses Natural Language Processing (NLP) and Machine Learning to understand opinions expressed in text.

2. Objectives

- Analyse text automatically.
- Classify text into three sentiment categories.
- Understand how NLP works in real-world applications.
- Build an interactive frontend for sentiment prediction.

3. Technologies Used

- Python
- Pandas
- NLTK
- Scikit-learn
- TF-IDF Vectorizer
- Logistic Regression
- Streamlit
- Matplotlib
- Seaborn

4. Project Structure

Sentiment_Analysis/
│
├── data/
│   └── Texts_v2.csv
│
├── app.py
├── main.py
├── generate_dataset.py
├── improve_dataset.py
├── sentiment_model.pkl
├── tfidf_vectorizer.pkl
├── README.md

5. Methodology

1. Dataset collection and preparation.
2. Text preprocessing.
3. Tokenization and lemmatization.
4. Feature extraction using TF-IDF.
5. Model training using Logistic Regression.
6. Model evaluation.
7. Sentiment prediction through Streamlit frontend.

6. Machine Learning Model

Algorithm: Logistic Regression

Feature Extraction: TF-IDF Vectorizer

Sentiment Categories:

- Positive
- Negative
- Neutral

7. Frontend Features

- User-friendly interface.
- Text input facility.
- Sentiment prediction button.
- Sentiment result display.
- Confidence score display.
- Clear input functionality.

8. Model Evaluation

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

Reported test accuracy: [97%]

9. How to Run the Project

Install dependencies

pip install pandas nltk scikit-learn streamlit matplotlib seaborn joblib wordcloud

Run the application

streamlit run app.py

Open the local URL displayed in your terminal.

10. Future Improvements

- Use larger and more diverse real-world datasets.
- Improve prediction of complex sentences and negations.
- Explore advanced NLP models.
- Support multiple languages.
- Deploy the application online.

11. Conclusion

This project demonstrates how Natural Language Processing and Machine Learning can be used to classify social media text into sentiment categories. It also provides an interactive interface for users to test sentiment predictions.

12. Author

Developed as a Machine Learning and NLP portfolio project.
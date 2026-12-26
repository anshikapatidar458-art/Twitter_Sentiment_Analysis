# Twitter Sentiment Analysis using NLP

## 1. Project Overview

This project focuses on analyzing text and identifying its sentiment using Natural Language Processing (NLP) and Machine Learning.

The system classifies text into three sentiment categories:
- Positive
- Negative
- Neutral

It also provides an interactive web interface developed using Streamlit, allowing users to enter text and receive sentiment predictions.

## 2. Project Objectives

- Clean and preprocess textual data.
- Perform text preprocessing using regular expressions and lemmatization.
- Convert text into numerical features using TF-IDF.
- Train a Logistic Regression classification model.
- Evaluate model performance.
- Develop an interactive sentiment prediction application.

## 3. Technologies Used

- Python
- Pandas
- NLTK
- Scikit-learn
- TF-IDF
- Logistic Regression
- Streamlit
- Joblib

## 4. Project Structure

```text
Twitter_Sentiment_Analysis/
│
├── main.py
├── app.py
├── preprocessing.py
├── Texts_v2.csv
├── sentiment_model.pkl
├── tfidf_vectorizer.pkl
├── requirements.txt
└── README.md
```

## 5. Installation

Clone the repository:

```bash
git clone https://github.com/anshikapatidar458-art/Twitter_Sentiment_Analysis.git
```

Navigate to the project folder:

```bash
cd Twitter_Sentiment_Analysis
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## 6. How to Run the Project

To train the model:

```bash
python main.py
```

To launch the Streamlit application:

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal to use the application.

## 7. Machine Learning Approach

The project uses the following workflow:

1. Dataset loading and exploration.
2. Text cleaning and preprocessing.
3. Lemmatization.
4. TF-IDF feature extraction.
5. Logistic Regression model training.
6. Model evaluation and sentiment prediction.

## 8. Application Features

- Text-based sentiment prediction.
- Three sentiment categories: Positive, Negative and Neutral.
- Interactive Streamlit interface.
- Confidence scores for sentiment predictions.
- Saved model and vectorizer for prediction.

## 9. Model Evaluation

The model is evaluated using:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

Refer to the actual evaluation output from `main.py` for the final performance metrics.

## 10. Author

**Anshika Patidar**

Project: Twitter Sentiment Analysis using NLP

Developed as part of an internship project.

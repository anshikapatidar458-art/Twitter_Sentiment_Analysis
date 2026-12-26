import pandas as pd 
from preprocessing import clean_tweet
print("\n--- CHECKING PREPROCESSING ---")

test_sentences = [
    "This product is terrible",
    "This product is not good",
    "This product is amazing"
]

for sentence in test_sentences:
    print(sentence, " --> ", clean_tweet(sentence))

df = pd.read_csv("data/Texts_v2.csv")
print("\nGroups appearing in multiple splits:")
print(df.groupby("group_id")["split"].nunique().value_counts())

print("\nAny leakage?")
print((df.groupby("group_id")["split"].nunique() > 1).any())
print(df.head())
print(df.info())
print(df["label"].value_counts())

# Checking missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Checking duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())
# Remove rows where tweet text is missing
df = df.dropna(subset=["text"])

# Remove exact duplicate rows
df = df.drop_duplicates()

print("Dataset shape after cleaning:", df.shape)



# Apply cleaning to all tweets
df["clean_text"] = df["text"].apply(clean_tweet)

print(df[["text", "clean_text"]].head())

import nltk

from nltk.stem import WordNetLemmatizer

# Download required dictionary
nltk.download("wordnet")
nltk.download("omw-1.4")

lemmatizer = WordNetLemmatizer()

def lemmatize_tweet(text):

    words = text.split()

    lemmatized_words = [
        lemmatizer.lemmatize(word)
        for word in words
    ]

    return " ".join(lemmatized_words)


# Apply lemmatization
df["clean_text"] = df["clean_text"].apply(lemmatize_tweet)

print(df[["text", "clean_text"]].head())

from collections import Counter

# Separate tweets by sentiment
positive_text = " ".join(
    df[df["label"] == "positive"]["clean_text"]
)

negative_text = " ".join(
    df[df["label"] == "negative"]["clean_text"]
)

neutral_text = " ".join(
    df[df["label"] == "neutral"]["clean_text"]
)

# Count word frequencies
positive_words = Counter(positive_text.split())
negative_words = Counter(negative_text.split())
neutral_words = Counter(neutral_text.split())

print("Positive words:")
print(positive_words.most_common(10))

print("\nNegative words:")
print(negative_words.most_common(10))

print("\nNeutral words:")
print(neutral_words.most_common(10))

import matplotlib.pyplot as plt
from wordcloud import WordCloud

# Create separate WordClouds
positive_wc = WordCloud(
    width=800,
    height=400,
    background_color="white"
).generate(positive_text)

negative_wc = WordCloud(
    width=800,
    height=400,
    background_color="white"
).generate(negative_text)

neutral_wc = WordCloud(
    width=800,
    height=400,
    background_color="white"
).generate(neutral_text)


# Display Positive WordCloud
plt.figure(figsize=(10, 5))
plt.imshow(positive_wc, interpolation="bilinear")
plt.axis("off")
plt.title("Positive Sentiment")
plt.show()


# Display Negative WordCloud
plt.figure(figsize=(10, 5))
plt.imshow(negative_wc, interpolation="bilinear")
plt.axis("off")
plt.title("Negative Sentiment")
plt.show()


# Display Neutral WordCloud
plt.figure(figsize=(10, 5))
plt.imshow(neutral_wc, interpolation="bilinear")
plt.axis("off")
plt.title("Neutral Sentiment")
plt.show()
# Save cleaned dataset
df.to_csv("data/cleaned_tweets.csv", index=False)

print("Cleaned dataset saved successfully!")
# Save cleaned dataset into a CSV file

df.to_csv("data/cleaned_tweets.csv", index=False)

print("Cleaned dataset saved successfully!")

# WEEK 2 - Dataset Verification

print("\n--- WEEK 2 DATASET CHECK ---")

print("\nDataset Columns:")
print(df.columns.tolist())

print("\nDataset Shape:")
print(df.shape)

print("\nSentiment Distribution:")
print(df["label"].value_counts())

print("\nTrain, Validation and Test Distribution:")
print(df["split"].value_counts())

from sklearn.feature_extraction.text import TfidfVectorizer

# Separate datasets

# Separate datasets
train_df = df[df["split"] == "train"].copy()
val_df = df[df["split"] == "validation"].copy()
test_df = df[df["split"] == "test"].copy()
print("\n--- CHECKING DUPLICATE TEXTS ---")

print("Train-Validation duplicates:",
      len(set(train_df["clean_text"]) & set(val_df["clean_text"])))

print("Train-Test duplicates:",
      len(set(train_df["clean_text"]) & set(test_df["clean_text"])))

print("Validation-Test duplicates:",
      len(set(val_df["clean_text"]) & set(test_df["clean_text"])))
print("\n--- SAMPLE ORIGINAL NEUTRAL TWEETS ---")

neutral_samples = df[df["label"] == "neutral"]["text"].head(15)

for tweet in neutral_samples:
    print(tweet)
print("\n--- CHECKING GROUP OVERLAP ---")

print("Train and Validation overlap:",
      len(set(train_df["group_id"]) & set(val_df["group_id"])))

print("Train and Test overlap:",
      len(set(train_df["group_id"]) & set(test_df["group_id"])))

print("Validation and Test overlap:",
      len(set(val_df["group_id"]) & set(test_df["group_id"])))

# Additional training examples for negation
extra_tweets = pd.DataFrame({
    "clean_text": [
        "not good",
        "not happy",
        "not satisfied",
        "not working",
        "not worth",
        "not enjoyable",
        "not pleasant",
        "not bad",
        "product is average",
        "service is normal",
        "product is acceptable",
        "game is okay",
        "interface is average",
        "service is neither good nor bad",
        "product is neither good nor bad",
        "game is available today",
        "application works perfectly",
        "game works perfectly",
        "interface is fantastic",
    ],
    "label": [
        "negative",
        "negative",
        "negative",
        "negative",
        "negative",
        "negative",
        "negative",
        "positive",
        "neutral",
        "neutral",
        "neutral",
        "neutral",
        "neutral",
        "neutral",
        "neutral",
        "neutral",
        "positive",
        "positive",
        "positive",
    ]
})
print("\n--- NEGATIVE TRAINING EXAMPLES ---")

negative_samples = train_df[
    train_df["label"] == "negative"
]["clean_text"].head(20)

for tweet in negative_samples:
    print(tweet)

# Add examples only to training data
train_df = pd.concat(
    [train_df, extra_tweets],
    ignore_index=True
)


print("Training data after augmentation:", train_df.shape)

print("\n--- UPDATED CLASS DISTRIBUTION ---")
print(train_df["label"].value_counts())
# Create TF-IDF vectorizer
tfidf = TfidfVectorizer(
    max_features=1000,
    ngram_range=(1, 2),
    sublinear_tf=True
)

# Learn vocabulary from training data only
X_train = tfidf.fit_transform(train_df["clean_text"])
print("\n--- CHECKING TF-IDF VOCABULARY ---")

for word in ["terrible", "amazing", "good", "not"]:
    if word in tfidf.vocabulary_:
        print(word, "-> Present in vocabulary")
    else:
        print(word, "-> Missing from vocabulary")

# Transform validation and testing data
X_val = tfidf.transform(val_df["clean_text"])
X_test = tfidf.transform(test_df["clean_text"])

# Separate sentiment labels
y_train = train_df["label"]
y_val = val_df["label"]
y_test = test_df["label"]


# Display dataset shapes
print("\n--- DATASET PREPARATION ---")

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

print("Dataset preparation successful!")

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

print("Train-test split successful!")

from sklearn.linear_model import LogisticRegression
model = LogisticRegression(max_iter=1000)
# Create the model
print("\n--- CHECKING DATA LENGTHS ---")

print("X_train rows:", X_train.shape[0])
print("y_train rows:", len(y_train))

print("X_val rows:", X_val.shape[0])
print("y_val rows:", len(y_val))

print("X_test rows:", X_test.shape[0])
print("y_test rows:", len(y_test))

# Train using training data
model.fit(X_train, y_train)

print("\n--- CHECKING NEGATION LEARNING ---")

# Check whether 'not' exists in TF-IDF vocabulary
print("'not' in vocabulary:", "not" in tfidf.vocabulary_)

# Find training tweets containing 'not'
not_tweets = train_df[
    train_df["clean_text"].str.contains(
        r"\bnot\b", na=False
    )
]

print("\nTraining tweets containing 'not':")
print(not_tweets[["clean_text", "label"]].to_string(index=False))

print("\nLabel distribution for tweets containing 'not':")
print(not_tweets["label"].value_counts())

# Test a negative sentence
test_sentence = "I am not happy with this product"

cleaned_sentence = clean_tweet(test_sentence)
sentence_vector = tfidf.transform([cleaned_sentence])

print("\nCleaned sentence:", cleaned_sentence)
print("Prediction:", model.predict(sentence_vector)[0])
print("Probabilities:", model.predict_proba(sentence_vector))


print("\nModel trained successfully!")

# Check performance on validation data
val_predictions = model.predict(X_val)

from sklearn.metrics import accuracy_score, classification_report

val_accuracy = accuracy_score(y_val, val_predictions)

print("\nValidation Accuracy:", val_accuracy * 100, "%")

print("\nValidation Classification Report:")
print(classification_report(y_val, val_predictions))

print("\nActual label distribution:")
print(y_val.value_counts())

print("\nPredicted label distribution:")
print(pd.Series(val_predictions).value_counts())
from sklearn.metrics import accuracy_score, classification_report

# Predict test data
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy * 100, "%")

print(classification_report(y_test, y_pred))
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Predict test data
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy * 100, "%")

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
new_text = [
    "I really enjoy playing this game",
    "The game is absolutely horrible",
    "The interface is fantastic",
    "The game is very disappointing",
    "The application works perfectly",
    "I am frustrated with this game",
    "The game has a simple menu",
    "The interface is confusing",
    "I love the new game features",
    "The game is not enjoyable",
    "The application is working normally",
    "I hate the new interface"
]
# Convert sentence into TF-IDF
new_text_tfidf = tfidf.transform(new_text)

# Predict sentiment
prediction = model.predict(new_text_tfidf)

new_predictions = model.predict(new_text_tfidf)
print("\n--- SENTIMENT CONFIDENCE SCORES ---")

probabilities = model.predict_proba(new_text_tfidf)

for sentence, prediction, scores in zip(
    new_text, new_predictions, probabilities
):
    print("\nText:", sentence)
    print("Prediction:", prediction)

    for label, score in zip(model.classes_, scores):
        print(f"{label}: {score * 100:.2f}%")

for text, prediction in zip(new_text, new_predictions):
    print("Input:", text)
    print("Predicted Sentiment:", prediction)
    print("-" * 40)
print("Predicted Sentiment:", prediction[0])
from sklearn.metrics import accuracy_score, classification_report

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
new_text = [
    "I love this product",
    "This is the worst experience",
    "The service was okay",
    "The product is average",
    "It is neither good nor bad",
    "The product is acceptable"
]

new_text_tfidf = tfidf.transform(new_text)

predictions = model.predict(new_text_tfidf)

for text, prediction in zip(new_text, predictions):
    print("Text:", text)
    print("Sentiment:", prediction)
    print()

import joblib

joblib.dump(model, "sentiment_model.pkl")
joblib.dump(tfidf, "tfidf_vectorizer.pkl")

print("Model and vectorizer saved successfully!")
print("Perfectly in vocabulary:", "perfectly" in tfidf.vocabulary_)
print("Perfectly in training data:", train_df["clean_text"].str.contains("perfectly").any())

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, y_pred)

display = ConfusionMatrixDisplay(confusion_matrix=cm)

display.plot()
plt.title("Sentiment Analysis Confusion Matrix")
plt.show()

import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(7, 5))

sns.countplot(x='label', data=df)

plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Tweets")

plt.show()

import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)

plt.bar(['Logistic Regression'], [accuracy * 100])
plt.title("Model Accuracy")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)
plt.show()
print("\n--- CHECKING DATASET SPLITS ---")

print(df["split"].value_counts())

print("\nUnique split values:")
print(df["split"].unique())

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt

# Predict sentiments using test data
test_predictions = model.predict(X_test)

# Calculate final accuracy
test_accuracy = accuracy_score(y_test, test_predictions)

print("\n--- FINAL TEST RESULTS ---")

print("Test Accuracy:", test_accuracy * 100, "%")

# Display classification report
print("\nClassification Report:")
print(classification_report(y_test, test_predictions))

# Create confusion matrix
cm = confusion_matrix(y_test, test_predictions)

print("\nConfusion Matrix:")
print(cm)

# Display confusion matrix graph
display = ConfusionMatrixDisplay(confusion_matrix=cm)

display.plot()
plt.title("Final Test Confusion Matrix")
plt.show()
print("\n--- ACTUAL TRAINING LABELS ---")
print(y_train.value_counts())

print("\n--- ACTUAL TEST LABELS ---")
print(y_test.value_counts())

print("\n--- MODEL PREDICTIONS ---")
print(pd.Series(test_predictions).value_counts())

import joblib

# Load saved model and vectorizer
loaded_model = joblib.load("sentiment_model.pkl")
loaded_vectorizer = joblib.load("tfidf_vectorizer.pkl")

# Custom sentences
sentences = [
    "I absolutely love this!",
    "This is a terrible experience",
    "The product is average"
]

# Convert text into numerical form
data = loaded_vectorizer.transform(sentences)

# Predict sentiment
predictions = loaded_model.predict(data)

# Display results
for text, prediction in zip(sentences, predictions):
    print(text, ":", prediction)

import joblib

model = joblib.load("sentiment_model.pkl")

print("Model classes:", model.classes_)

texts = [
    "I love this update",
    "This is amazing",
    "This is terrible",
    "The app is available today"
]

vectorizer = joblib.load("tfidf_vectorizer.pkl")

for text in texts:
    features = vectorizer.transform([text])
    prediction = model.predict(features)
    print(text, ":", prediction[0])
print("\n--- CHECKING NEGATIVE TRAINING EXAMPLES ---")

negative_tweets = train_df[
    train_df["label"] == "negative"
]

print("\nSample negative tweets:")
print(negative_tweets["text"].head(15).to_string(index=False))

print("\nSample cleaned negative tweets:")
print(negative_tweets["clean_text"].head(15).to_string(index=False))
print("\n--- SAMPLE NEUTRAL TWEETS ---")

neutral_tweets = train_df[
    train_df["label"] == "neutral"
]

print("\nSample neutral tweets:")
print(neutral_tweets["text"].head(20).to_string(index=False))

print("\nSample cleaned neutral tweets:")
print(neutral_tweets["clean_text"].head(20).to_string(index=False))
print("\n--- TESTING NEUTRAL LANGUAGE ---")

neutral_test = [
    "The game is available today",
    "I tried the game yesterday",
    "The product is okay",
    "The product is average",
    "The product is acceptable",
    "The service is normal"
]

neutral_vectors = tfidf.transform(neutral_test)
neutral_predictions = model.predict(neutral_vectors)

for sentence, prediction in zip(neutral_test, neutral_predictions):
    print(sentence, "-->", prediction)
print("\n--- TESTING SENTIMENT WORDS ---")

test_sentences = [
    "I am happy with this product",
    "I am unhappy with this product",
    "This product is terrible",
    "I hate this product",
    "This product is not good",
    "This product is amazing"
]

test_vectors = tfidf.transform(test_sentences)
predictions = model.predict(test_vectors)

for sentence, prediction in zip(test_sentences, predictions):
    print(f"{sentence} --> {prediction}")

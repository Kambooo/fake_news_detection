from pathlib import Path

import pandas as pd
import joblib

from sklearn.model_selection import (
    train_test_split
)

from sklearn.feature_extraction.text import (
    TfidfVectorizer
)

from sklearn.linear_model import (
    LogisticRegression
)

from sklearn.metrics import (
    accuracy_score
)

from app.services.preprocessing import (
    clean_text
)

BASE_DIR = Path(__file__).resolve().parent.parent

fake_path = (
    BASE_DIR /
    "data" /
    "Fake.csv"
)

true_path = (
    BASE_DIR /
    "data" /
    "True.csv"
)

fake = pd.read_csv(fake_path)
real = pd.read_csv(true_path)

fake["label"] = 1
real["label"] = 0

df = pd.concat([
    fake,
    real
])

df = df.sample(
    frac=1,
    random_state=42
)

df["text"] = df["text"].apply(
    clean_text
)

X = df["text"]
y = df["label"]

vectorizer = TfidfVectorizer(
    max_features=10000
)

X = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = (
    train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )
)

model = LogisticRegression(
    max_iter=1000
)

model.fit(
    X_train,
    y_train
)

predictions = model.predict(
    X_test
)

accuracy = accuracy_score(
    y_test,
    predictions
)

print(
    f"Accuracy: {accuracy}"
)

joblib.dump(
    model,
    BASE_DIR /
    "ml_models" /
    "logistic_regression.pkl"
)

joblib.dump(
    vectorizer,
    BASE_DIR /
    "ml_models" /
    "tfidf_vectorizer.pkl"
)

print("Model saved.")
import joblib

MODELS = {
    "logistic": joblib.load(
        "ml_models/logistic_regression.pkl"
    ),

    "svm": joblib.load(
        "ml_models/svm.pkl"
    ),

    "random_forest": joblib.load(
        "ml_models/random_forest.pkl"
    )
}

VECTORIZER = joblib.load(
    "ml_models/tfidf_vectorizer.pkl"
)
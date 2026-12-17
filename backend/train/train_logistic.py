"""Train TF-IDF + Logistic Regression. Run from backend/: python -m train.train_logistic"""

from sklearn.linear_model import LogisticRegression

from train.common import RANDOM_STATE, train_and_save

MODEL_KEY = "logistic"  # name used by the API
MODEL_FILE = "logistic_regression"
DISPLAY_NAME = "Logistic Regression"


def build_classifier():
    # alpha = 1 / C = 0.125 (C = 8): the lowest validation Brier score in
    # train/tune.py (ml_models/tuning.json); the untuned default was alpha = 1.
    return LogisticRegression(alpha=0.125, max_iter=1000, random_state=RANDOM_STATE)


def main(data=None):
    return train_and_save(MODEL_KEY, MODEL_FILE, DISPLAY_NAME, build_classifier(), data)


if __name__ == "__main__":
    main()

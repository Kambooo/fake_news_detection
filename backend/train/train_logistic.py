"""Train TF-IDF + Logistic Regression. Run from backend/: python -m train.train_logistic"""

from sklearn.linear_model import LogisticRegression

from train.common import RANDOM_STATE, train_and_save

MODEL_NAME = "logistic_regression"


def build_classifier():
    return LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)


def main(df=None):
    return train_and_save(MODEL_NAME, build_classifier(), df)


if __name__ == "__main__":
    main()

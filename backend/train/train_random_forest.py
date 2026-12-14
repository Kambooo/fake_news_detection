"""Train TF-IDF + Random Forest. Run from backend/: python -m train.train_random_forest"""

from sklearn.ensemble import RandomForestClassifier

from train.common import RANDOM_STATE, train_and_save

MODEL_KEY = "random_forest"  # name used by the API
MODEL_FILE = "random_forest"
DISPLAY_NAME = "Random Forest"


def build_classifier():
    return RandomForestClassifier(
        n_estimators=200,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


def main(data=None):
    return train_and_save(MODEL_KEY, MODEL_FILE, DISPLAY_NAME, build_classifier(), data)


if __name__ == "__main__":
    main()

"""Train TF-IDF + Random Forest. Run from backend/: python -m train.train_random_forest"""

from sklearn.ensemble import RandomForestClassifier

from train.common import RANDOM_STATE, train_and_save

MODEL_NAME = "random_forest"


def build_classifier():
    return RandomForestClassifier(
        n_estimators=200,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


def main(df=None):
    return train_and_save(MODEL_NAME, build_classifier(), df)


if __name__ == "__main__":
    main()

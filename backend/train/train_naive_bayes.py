"""Train TF-IDF + calibrated Complement Naive Bayes.
Run from backend/: python -m train.train_naive_bayes

Complement NB is the Naive Bayes variant designed for text classification
(Rennie et al., 2003). Naive Bayes assumes words are independent, which tends
to push its probabilities towards 0 and 1, so it is wrapped in
CalibratedClassifierCV (sigmoid, 5-fold) like the SVM.
"""

from sklearn.calibration import CalibratedClassifierCV
from sklearn.naive_bayes import ComplementNB

from train.common import train_and_save

MODEL_KEY = "naive_bayes"  # name used by the API
MODEL_FILE = "naive_bayes"
DISPLAY_NAME = "Naive Bayes (calibrated)"


def build_classifier():
    # alpha = 0.01: the lowest validation Brier score in train/tune.py
    # (ml_models/tuning.json); the untuned default was 1.0. It is the smallest
    # value in the grid, and the gains were shrinking towards it (Brier 0.0970
    # at 1, 0.0909 at 0.03, 0.0901 at 0.01).
    return CalibratedClassifierCV(ComplementNB(alpha=0.01), method="sigmoid", cv=5)


def main(data=None):
    return train_and_save(MODEL_KEY, MODEL_FILE, DISPLAY_NAME, build_classifier(), data)


if __name__ == "__main__":
    main()

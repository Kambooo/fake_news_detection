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
    return CalibratedClassifierCV(ComplementNB(alpha=1.0), method="sigmoid", cv=5)


def main(data=None):
    return train_and_save(MODEL_KEY, MODEL_FILE, DISPLAY_NAME, build_classifier(), data)


if __name__ == "__main__":
    main()

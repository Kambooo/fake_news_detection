"""Train TF-IDF + calibrated LinearSVC. Run from backend/: python -m train.train_svm

LinearSVC has no predict_proba, so it is wrapped in CalibratedClassifierCV
(Platt/sigmoid scaling, 5-fold) to output real probabilities.
"""

from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import LinearSVC

from train.common import RANDOM_STATE, train_and_save

MODEL_KEY = "svm"  # name used by the API
MODEL_FILE = "svm"
DISPLAY_NAME = "Linear SVM (calibrated)"


def build_classifier():
    # C = 1 had the lowest validation Brier score in train/tune.py
    # (ml_models/tuning.json), so the untuned setting stays.
    return CalibratedClassifierCV(
        LinearSVC(C=1.0, random_state=RANDOM_STATE),
        method="sigmoid",
        cv=5,
    )


def main(data=None):
    return train_and_save(MODEL_KEY, MODEL_FILE, DISPLAY_NAME, build_classifier(), data)


if __name__ == "__main__":
    main()

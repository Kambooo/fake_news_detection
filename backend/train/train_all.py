"""Train every served model. Run from backend/: python -m train.train_all

Uses ISOT + external (WELFake non-ISOT) data if downloaded, else ISOT only.
"""

from train import train_logistic, train_naive_bayes, train_random_forest, train_svm
from train.common import load_training_data


def main():
    data = load_training_data()
    for module in (train_logistic, train_svm, train_random_forest, train_naive_bayes):
        module.main(data)


if __name__ == "__main__":
    main()

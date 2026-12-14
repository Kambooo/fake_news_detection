"""Train every model on the same split. Run from backend/: python -m train.train_all"""

from train import train_logistic, train_random_forest, train_svm
from train.common import load_dataset


def main():
    df = load_dataset()
    for module in (train_logistic, train_svm, train_random_forest):
        module.main(df)


if __name__ == "__main__":
    main()

"""
Shared data loading and train/test split for ALL models between Sanjida, Shafi and Amelia's runs
"""
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold

#agreed settings (do not change without telling the group)
DATA_PATH    = "winequality-red-2.csv"
RANDOM_STATE = 0  # used for the split, the CV folds and the models
TEST_SIZE    = 0.30
N_FOLDS      = 5

FEATURES = ['fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar', 'chlorides',
            'free sulfur dioxide', 'total sulfur dioxide', 'density', 'pH', 'sulphates', 'alcohol']
TARGET = 'quality'


def load_data(path=DATA_PATH):
    data = pd.read_csv(path, sep=";", names=FEATURES + [TARGET], header=None, skiprows=1)
    data = data.drop_duplicates().reset_index(drop=True)
    return data


def get_split(path=DATA_PATH):
    data = load_data(path)
    X = data[FEATURES]
    y = data[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)


def get_cv():
    return StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def check_split(X_train, X_test, y_train, y_test):
    print(f"train: {X_train.shape}   test: {X_test.shape}")
    counts = pd.DataFrame({"train": y_train.value_counts().sort_index(),
                           "test": y_test.value_counts().sort_index()}).T
    print(counts.to_string())
    print("first 5 test indices:", list(X_test.index[:5]))
    print(f"checksum (sum of X_test): {X_test.values.sum():.4f}")

if __name__ == "__main__":
    check_split(*get_split())

"""
model.py
--------
Trains a Logistic Regression classifier for fraud detection.
"""

import pickle
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


def train_model(X, y, test_size: float = 0.3, random_state: int = 42):
    """
    Split data and train a Logistic Regression model.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target labels.
    test_size : float
        Proportion of data reserved for testing.
    random_state : int
        Reproducibility seed.

    Returns
    -------
    model : LogisticRegression
    X_train, X_test, y_train, y_test : split datasets
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model = LogisticRegression(max_iter=1000, random_state=random_state)
    model.fit(X_train, y_train)

    print(f"[Model] Training complete | Train size: {len(X_train)}, Test size: {len(X_test)}")
    return model, X_train, X_test, y_train, y_test


def save_model(model, path: str = "../outputs/model.pkl"):
    """Persist the trained model to disk."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"[Model] Saved to {path}")


def load_model(path: str = "../outputs/model.pkl"):
    """Load a previously saved model."""
    with open(path, "rb") as f:
        model = pickle.load(f)
    print(f"[Model] Loaded from {path}")
    return model

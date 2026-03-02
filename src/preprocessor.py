"""
preprocessor.py
---------------
Handles class imbalance via oversampling (upsampling minority class).
"""

import pandas as pd
from sklearn.utils import resample


def balance_dataset(df: pd.DataFrame, target_col: str = "Fraud", random_state: int = 42) -> pd.DataFrame:
    """
    Balance an imbalanced dataset by upsampling the minority class.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe containing features and target.
    target_col : str
        Name of the binary target column.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Balanced dataframe with equal class distribution.
    """
    df_majority = df[df[target_col] == 0]
    df_minority = df[df[target_col] == 1]

    df_minority_upsampled = resample(
        df_minority,
        replace=True,
        n_samples=len(df_majority),
        random_state=random_state,
    )

    df_balanced = pd.concat([df_majority, df_minority_upsampled]).sample(frac=1, random_state=random_state).reset_index(drop=True)

    print(f"[Preprocessor] Before balancing → Majority: {len(df_majority)}, Minority: {len(df_minority)}")
    print(f"[Preprocessor] After balancing  → Total: {len(df_balanced)} (50/50 split)")
    return df_balanced


def split_features_target(df: pd.DataFrame, target_col: str = "Fraud"):
    """
    Split dataframe into feature matrix X and target vector y.

    Returns
    -------
    X : pd.DataFrame, y : pd.Series
    """
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    return X, y

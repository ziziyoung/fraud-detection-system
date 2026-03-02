"""
anomaly_detector.py
------------------
Unsupervised anomaly detection (e.g., Isolation Forest) for fraud scoring.
Can be used on transaction-level or account-level aggregated features to flag outliers.
"""

from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def fit_isolation_forest(
    X: np.ndarray,
    contamination: float = 0.05,
    random_state: int = 42,
) -> Tuple[IsolationForest, StandardScaler]:
    """
    Fit Isolation Forest and a scaler on feature matrix X.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix (n_samples, n_features).
    contamination : float
        Expected proportion of anomalies (e.g., 0.05 for 5%).
    random_state : int
        Reproducibility.

    Returns
    -------
    iso_forest : IsolationForest
    scaler : StandardScaler
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    iso_forest = IsolationForest(contamination=contamination, random_state=random_state)
    iso_forest.fit(X_scaled)
    return iso_forest, scaler


def predict_anomalies(
    iso_forest: IsolationForest,
    scaler: StandardScaler,
    X: np.ndarray,
) -> np.ndarray:
    """
    Predict anomaly labels: 1 = normal, -1 = anomaly (fraud candidate).

    Returns
    -------
    np.ndarray
        Shape (n_samples,) with values in {1, -1}.
    """
    X_scaled = scaler.transform(X)
    return iso_forest.predict(X_scaled)


def anomaly_scores(
    iso_forest: IsolationForest,
    scaler: StandardScaler,
    X: np.ndarray,
) -> np.ndarray:
    """
    Return anomaly score (negative = more anomalous).

    Returns
    -------
    np.ndarray
        Shape (n_samples,). Lower values indicate more anomalous.
    """
    X_scaled = scaler.transform(X)
    return iso_forest.decision_function(X_scaled)


def run_transaction_anomaly_detection(
    transactions: pd.DataFrame,
    feature_columns: Optional[list] = None,
    contamination: float = 0.05,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Run Isolation Forest on transaction-level features and add anomaly_score and fraud_detected columns.

    Parameters
    ----------
    transactions : pd.DataFrame
        Must contain numeric columns to use as features (e.g., amount, hour, is_foreign, is_high_risk).
    feature_columns : list, optional
        Columns to use; if None, use ['amount', 'hour', 'is_foreign', 'is_high_risk'] (or similar).
    contamination : float
        Expected fraction of anomalies.
    random_state : int
        Seed.

    Returns
    -------
    pd.DataFrame
        Copy of transactions with added columns: anomaly_score (predict), fraud_detected (1 if anomaly else 0).
    """
    if feature_columns is None:
        cand = ["amount", "hour", "is_foreign", "is_high_risk"]
        feature_columns = [c for c in cand if c in transactions.columns]
    if not feature_columns:
        raise ValueError("No feature columns found in transactions.")

    X = transactions[feature_columns].values.astype(np.float64)
    iso_forest, scaler = fit_isolation_forest(X, contamination=contamination, random_state=random_state)
    pred = predict_anomalies(iso_forest, scaler, X)
    scores = anomaly_scores(iso_forest, scaler, X)

    out = transactions.copy()
    out["anomaly_score"] = pred
    out["fraud_detected"] = (pred == -1).astype(int)
    out["anomaly_decision_score"] = scores
    return out

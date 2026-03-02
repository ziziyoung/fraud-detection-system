"""
graph_builder.py
----------------
Builds a PyTorch Geometric Data object from transaction graph DataFrame.
Nodes = accounts, edges = transactions; node features from transaction aggregates + optional LLM features.
"""

from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data


def build_node_features(
    transactions: pd.DataFrame,
    n_accounts: int,
    llm_feature_matrix: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Build per-account (node) feature matrix from transaction table.

    Features per account (aggregated over all transactions where account is sender or receiver):
    - mean_amount, std_amount, sum_amount
    - mean_hour, count_transactions
    - frac_foreign, frac_high_risk
    - (optional) LLM-derived feature vector appended

    Parameters
    ----------
    transactions : pd.DataFrame
        Must have sender_id, receiver_id, amount, hour, is_foreign, is_high_risk.
    n_accounts : int
        Number of nodes (accounts).
    llm_feature_matrix : np.ndarray, optional
        Shape (n_accounts, n_llm_features). If provided, appended to statistical features.

    Returns
    -------
    np.ndarray
        Shape (n_accounts, n_features).
    """
    stats_rows = []
    for aid in range(n_accounts):
        out = transactions[transactions["sender_id"] == aid]
        inc = transactions[transactions["receiver_id"] == aid]
        all_tx = pd.concat([out, inc], ignore_index=True)

        if len(all_tx) == 0:
            mean_amt = std_amt = sum_amt = 0.0
            mean_hr = 0.0
            n_tx = 0
            frac_foreign = frac_high_risk = 0.0
        else:
            mean_amt = float(all_tx["amount"].mean())
            std_amt = float(all_tx["amount"].std())
            if np.isnan(std_amt):
                std_amt = 0.0
            sum_amt = float(all_tx["amount"].sum())
            mean_hr = float(all_tx["hour"].mean())
            n_tx = len(all_tx)
            frac_foreign = float(all_tx["is_foreign"].mean())
            frac_high_risk = float(all_tx["is_high_risk"].mean())

        row = [mean_amt, std_amt, sum_amt, mean_hr, n_tx, frac_foreign, frac_high_risk]
        stats_rows.append(row)

    X = np.array(stats_rows, dtype=np.float32)
    # Normalize to avoid scale issues in GNN
    for j in range(X.shape[1]):
        col = X[:, j]
        if col.std() > 1e-8:
            X[:, j] = (col - col.mean()) / col.std()
        else:
            X[:, j] = 0.0

    if llm_feature_matrix is not None:
        if llm_feature_matrix.shape[0] != n_accounts:
            raise ValueError(
                f"llm_feature_matrix has {llm_feature_matrix.shape[0]} rows, expected {n_accounts}"
            )
        X = np.hstack([X, llm_feature_matrix.astype(np.float32)])

    return X


def transactions_to_pyg_data(
    transactions: pd.DataFrame,
    n_accounts: int,
    node_features: Optional[np.ndarray] = None,
    train_ratio: float = 0.7,
    random_state: int = 42,
) -> Tuple[Data, pd.Series]:
    """
    Convert transaction DataFrame to PyTorch Geometric Data for node classification.

    Nodes = accounts (0 .. n_accounts-1). Edges = directed transactions; made undirected
    by adding reverse edges. Labels = account-level fraud (1 if account is fraud, 0 otherwise).

    Parameters
    ----------
    transactions : pd.DataFrame
        Must have sender_id, receiver_id, amount, hour, is_foreign, is_high_risk, account_fraud.
    n_accounts : int
        Number of nodes.
    node_features : np.ndarray, optional
        Precomputed (n_accounts, n_features). If None, built from transactions.
    train_ratio : float
        Fraction of nodes used for training (mask).
    random_state : int
        Random seed for train/val/test split.

    Returns
    -------
    data : torch_geometric.data.Data
        With x, edge_index, y, train_mask, test_mask.
    account_labels : pd.Series
        account_id -> 0/1 label.
    """
    rng = np.random.default_rng(random_state)

    # Account-level labels: from sender's account_fraud (each row has account_fraud for sender)
    by_sender = transactions.groupby("sender_id")["account_fraud"].max()
    labels = np.zeros(n_accounts, dtype=np.int64)
    for aid, lab in by_sender.items():
        if aid < n_accounts:
            labels[aid] = int(lab)
    account_labels = pd.Series(labels)

    # Edges: (sender, receiver) and (receiver, sender) for undirected
    edge_src = transactions["sender_id"].values
    edge_dst = transactions["receiver_id"].values
    edge_index = np.stack([edge_src, edge_dst], axis=0)
    edge_index_rev = np.stack([edge_dst, edge_src], axis=0)
    edge_index = np.concatenate([edge_index, edge_index_rev], axis=1)
    # Remove duplicates if any
    edge_index = np.unique(edge_index, axis=1)

    edge_index_t = torch.tensor(edge_index, dtype=torch.long)

    if node_features is None:
        node_features = build_node_features(transactions, n_accounts)
    x = torch.tensor(node_features, dtype=torch.float32)

    y = torch.tensor(labels, dtype=torch.long)

    # Train / test mask (node-level)
    indices = np.arange(n_accounts)
    rng.shuffle(indices)
    n_train = int(n_accounts * train_ratio)
    train_idx = indices[:n_train]
    test_idx = indices[n_train:]

    train_mask = torch.zeros(n_accounts, dtype=torch.bool)
    test_mask = torch.zeros(n_accounts, dtype=torch.bool)
    train_mask[train_idx] = True
    test_mask[test_idx] = True

    data = Data(
        x=x,
        edge_index=edge_index_t,
        y=y,
        train_mask=train_mask,
        test_mask=test_mask,
    )

    return data, account_labels

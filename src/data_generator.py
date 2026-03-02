"""
data_generator.py
-----------------
Generates synthetic transaction data for fraud detection, supporting:
- Tabular pipeline (per-transaction features + Fraud label)
- Graph pipeline (accounts as nodes, transactions as edges; account-level fraud labels)
- Optional text fields for LLM-based feature generation
"""

import numpy as np
import pandas as pd


def generate_transactions(
    n_samples: int = 1000,
    fraud_ratio: float = 0.05,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Generate a simulated transaction dataset with a given fraud ratio.
    Used by the tabular (LR) pipeline.

    Parameters
    ----------
    n_samples : int
        Total number of transactions to generate.
    fraud_ratio : float
        Proportion of fraudulent transactions (e.g., 0.05 = 5%).
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        DataFrame with features and binary Fraud label.
    """
    np.random.seed(random_state)

    n_fraud = int(fraud_ratio * n_samples)

    data = {
        "TransactionAmount": np.random.exponential(scale=100, size=n_samples),
        "TransactionTime": np.random.randint(0, 24, size=n_samples),
        "IsForeign": np.random.randint(0, 2, size=n_samples),
        "IsHighRiskCountry": np.random.randint(0, 2, size=n_samples),
        "Fraud": np.zeros(n_samples, dtype=int),
    }

    fraud_indices = np.random.choice(n_samples, n_fraud, replace=False)
    for idx in fraud_indices:
        data["Fraud"][idx] = 1

    df = pd.DataFrame(data)
    print(f"[DataGenerator] Generated {n_samples} transactions | Fraud: {n_fraud} ({fraud_ratio*100:.1f}%)")
    return df


# --- Transaction graph data (for GNN) -----------------------------------------

# Template descriptions for LLM feature generation (merchant / context)
TRANSACTION_DESCRIPTIONS = [
    "Online purchase electronics",
    "Grocery store payment",
    "ATM withdrawal",
    "International wire transfer",
    "Subscription renewal",
    "Restaurant payment",
    "Fuel station",
    "Pharmacy purchase",
    "Utility bill payment",
    "Peer-to-peer transfer",
    "Travel booking",
    "Cash advance",
    "Recurring subscription",
    "Retail purchase",
    "Healthcare payment",
]

FRAUD_DESCRIPTION_HINTS = [
    "Unusual high-value transfer",
    "Multiple rapid transactions",
    "Cross-border large amount",
    "Duplicate transaction attempt",
    "Stolen card usage pattern",
]


def generate_transaction_graph(
    n_accounts: int = 50,
    n_transactions: int = 500,
    fraud_ratio: float = 0.10,
    random_state: int = 42,
    include_descriptions: bool = True,
) -> pd.DataFrame:
    """
    Generate a transaction network: each row is a transaction between two accounts.
    A subset of accounts are labeled as fraudulent; their outgoing transactions are tagged.

    Parameters
    ----------
    n_accounts : int
        Number of distinct accounts (nodes in the graph).
    n_transactions : int
        Number of transactions (edges).
    fraud_ratio : float
        Proportion of accounts that are fraudulent (e.g., 0.10 = 10%).
    random_state : int
        Random seed.
    include_descriptions : bool
        If True, add a text column for LLM-based feature generation.

    Returns
    -------
    pd.DataFrame
        Columns: sender_id, receiver_id, amount, hour, is_foreign, is_high_risk,
                 description (optional), account_fraud (0/1 per account), transaction_fraud (0/1).
    """
    np.random.seed(random_state)
    rng = np.random.default_rng(random_state)

    n_fraud_accounts = max(1, int(n_accounts * fraud_ratio))
    fraud_account_ids = set(rng.choice(n_accounts, size=n_fraud_accounts, replace=False))

    rows = []
    for _ in range(n_transactions):
        sender = rng.integers(0, n_accounts)
        receiver = rng.integers(0, n_accounts)
        while receiver == sender:
            receiver = rng.integers(0, n_accounts)

        is_fraud_account = 1 if sender in fraud_account_ids else 0
        # Transaction is fraud if it originates from a fraud account (and optionally add noise)
        transaction_fraud = is_fraud_account

        amount = float(np.random.exponential(scale=100))
        hour = int(rng.integers(0, 24))
        is_foreign = int(rng.integers(0, 2))
        is_high_risk = int(rng.integers(0, 2))

        if include_descriptions:
            if transaction_fraud and rng.random() < 0.6:
                desc = rng.choice(FRAUD_DESCRIPTION_HINTS)
            else:
                desc = rng.choice(TRANSACTION_DESCRIPTIONS)
        else:
            desc = ""

        rows.append({
            "sender_id": sender,
            "receiver_id": receiver,
            "amount": amount,
            "hour": hour,
            "is_foreign": is_foreign,
            "is_high_risk": is_high_risk,
            "description": desc,
            "account_fraud": is_fraud_account,
            "transaction_fraud": transaction_fraud,
        })

    df = pd.DataFrame(rows)
    print(
        f"[DataGenerator] Graph data: {n_accounts} accounts, {n_transactions} transactions | "
        f"Fraud accounts: {n_fraud_accounts} ({fraud_ratio*100:.1f}%)"
    )
    return df


def get_account_labels_from_transaction_graph(transactions_df: pd.DataFrame) -> pd.Series:
    """
    From a transaction graph DataFrame (with sender_id, receiver_id, account_fraud),
    return a Series of account_id -> fraud label (1 if any transaction has account_fraud=1 for that account).

    Parameters
    ----------
    transactions_df : pd.DataFrame
        Must have columns sender_id, account_fraud.

    Returns
    -------
    pd.Series
        Index = account_id, value = 0 or 1.
    """
    # By construction in generate_transaction_graph, account_fraud is set per row for sender.
    # So we take max per sender_id to get account-level label.
    by_sender = transactions_df.groupby("sender_id")["account_fraud"].max()
    return by_sender


if __name__ == "__main__":
    df = generate_transactions()
    df.to_csv("data/transactions.csv", index=False)
    print(df.head())
    print(df["Fraud"].value_counts())

    graph_df = generate_transaction_graph(n_accounts=50, n_transactions=500, include_descriptions=True)
    graph_df.to_csv("data/transactions_graph.csv", index=False)
    print(graph_df.head())
    print("Account fraud (by sender):", get_account_labels_from_transaction_graph(graph_df).sum())

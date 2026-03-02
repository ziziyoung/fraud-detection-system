"""
llm_features.py
---------------
LLM / embedding-based feature generation for fraud detection.
Produces per-account semantic features from transaction descriptions (e.g., for use as node features in GNN).
Uses sentence-transformers when available; falls back to keyword-based numeric features otherwise.
"""

from typing import List, Optional

import numpy as np
import pandas as pd


def _get_account_descriptions(transactions: pd.DataFrame, n_accounts: int) -> List[str]:
    """Aggregate transaction descriptions per account (sender side) into one string per account."""
    texts = []
    for aid in range(n_accounts):
        subset = transactions[transactions["sender_id"] == aid]
        if "description" in subset.columns and subset["description"].notna().any():
            descs = " | ".join(subset["description"].dropna().astype(str).tolist())
        else:
            descs = "no description"
        texts.append(descs)
    return texts


def _fallback_embedding(texts: List[str], dim: int = 16, seed: int = 42) -> np.ndarray:
    """
    Fallback when sentence_transformers is not available: simple keyword-based + hash features.
    Produces deterministic numeric features from text (e.g., risk-related tokens).
    """
    rng = np.random.RandomState(seed)
    risk_tokens = {"unusual", "high-value", "transfer", "multiple", "rapid", "cross-border", "large", "duplicate", "stolen"}
    X = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        t_lower = t.lower()
        for j, tok in enumerate(risk_tokens):
            if j >= dim:
                break
            X[i, j] = 1.0 if tok in t_lower else 0.0
        # Fill rest with simple hash-based values for variability
        for j in range(len(risk_tokens), dim):
            X[i, j] = (hash(t + str(j)) % 1000) / 1000.0
    return X


def get_embedding_features(
    transactions: pd.DataFrame,
    n_accounts: int,
    embedding_dim: int = 16,
    use_encoder: bool = True,
    encoder_name: str = "all-MiniLM-L6-v2",
) -> np.ndarray:
    """
    Generate per-account feature vectors from transaction descriptions.

    If sentence_transformers is installed and use_encoder=True, uses a small transformer
    to embed the aggregated description text per account; then projects to embedding_dim
    if the model dimension is larger. Otherwise uses a keyword-based fallback.

    Parameters
    ----------
    transactions : pd.DataFrame
        Must have sender_id and description (or compatible) columns.
    n_accounts : int
        Number of accounts (nodes).
    embedding_dim : int
        Desired feature dimension per account.
    use_encoder : bool
        If True, try to use sentence_transformers.
    encoder_name : str
        Model name for sentence_transformers.

    Returns
    -------
    np.ndarray
        Shape (n_accounts, embedding_dim), float32.
    """
    texts = _get_account_descriptions(transactions, n_accounts)

    if use_encoder:
        try:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(encoder_name)
            emb = model.encode(texts, convert_to_numpy=True)
            emb = np.array(emb, dtype=np.float32)
            if emb.shape[1] > embedding_dim:
                # Project down by taking first embedding_dim dimensions
                emb = emb[:, :embedding_dim]
            elif emb.shape[1] < embedding_dim:
                # Pad with zeros
                pad = np.zeros((emb.shape[0], embedding_dim - emb.shape[1]), dtype=np.float32)
                emb = np.hstack([emb, pad])
            return emb
        except Exception:
            pass

    return _fallback_embedding(texts, dim=embedding_dim)


def add_llm_features_to_transactions(
    transactions: pd.DataFrame,
    n_accounts: int,
    embedding_dim: int = 16,
) -> np.ndarray:
    """
    Convenience wrapper: compute LLM/embedding features for each account for use in the graph.

    Returns
    -------
    np.ndarray
        (n_accounts, embedding_dim) for use in build_node_features(..., llm_feature_matrix=...).
    """
    return get_embedding_features(
        transactions,
        n_accounts,
        embedding_dim=embedding_dim,
        use_encoder=True,
    )

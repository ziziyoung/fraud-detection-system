"""
tests/test_graph_pipeline.py
----------------------------
Tests for GraphML + LLM feature pipeline: data generation, graph building, LLM fallback, anomaly detection.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data_generator import (
    generate_transaction_graph,
    get_account_labels_from_transaction_graph,
)
from llm_features import get_embedding_features, _get_account_descriptions
from anomaly_detector import fit_isolation_forest, predict_anomalies, run_transaction_anomaly_detection


# ── Transaction graph data ─────────────────────────────────────────────────────

class TestTransactionGraphData:
    def test_graph_data_shape(self):
        df = generate_transaction_graph(n_accounts=30, n_transactions=200, fraud_ratio=0.1, random_state=42)
        assert len(df) == 200
        assert set(df.columns) >= {"sender_id", "receiver_id", "amount", "hour", "account_fraud", "transaction_fraud"}

    def test_sender_receiver_different(self):
        df = generate_transaction_graph(n_accounts=20, n_transactions=100, random_state=123)
        assert (df["sender_id"] != df["receiver_id"]).all()

    def test_account_labels(self):
        df = generate_transaction_graph(n_accounts=50, n_transactions=300, fraud_ratio=0.10, random_state=42)
        labels = get_account_labels_from_transaction_graph(df)
        assert labels.index.max() < 50
        assert set(labels.unique()).issubset({0, 1})


# ── Graph builder (requires torch, torch_geometric) ─────────────────────────────

class TestGraphBuilder:
    def test_node_features_shape(self):
        pytest.importorskip("torch")
        pytest.importorskip("torch_geometric")
        from graph_builder import build_node_features
        df = generate_transaction_graph(n_accounts=25, n_transactions=150, random_state=42)
        X = build_node_features(df, n_accounts=25)
        assert X.shape == (25, 7)

    def test_node_features_with_llm(self):
        pytest.importorskip("torch")
        pytest.importorskip("torch_geometric")
        from graph_builder import build_node_features
        df = generate_transaction_graph(n_accounts=20, n_transactions=100, include_descriptions=True, random_state=42)
        llm = np.random.RandomState(42).randn(20, 8).astype(np.float32)
        X = build_node_features(df, n_accounts=20, llm_feature_matrix=llm)
        assert X.shape == (20, 7 + 8)

    def test_pyg_data(self):
        pytest.importorskip("torch")
        pytest.importorskip("torch_geometric")
        from graph_builder import build_node_features, transactions_to_pyg_data
        df = generate_transaction_graph(n_accounts=30, n_transactions=200, random_state=42)
        data, labels = transactions_to_pyg_data(df, n_accounts=30, train_ratio=0.7, random_state=42)
        assert data.x.size(0) == 30
        assert data.x.size(1) == 7
        assert data.y.size(0) == 30
        assert data.edge_index.size(1) >= 200
        assert data.train_mask.sum() + data.test_mask.sum() == 30


# ── LLM features (fallback when no sentence_transformers) ──────────────────────

class TestLLMFeatures:
    def test_account_descriptions(self):
        df = generate_transaction_graph(n_accounts=10, n_transactions=50, include_descriptions=True, random_state=42)
        texts = _get_account_descriptions(df, n_accounts=10)
        assert len(texts) == 10

    def test_embedding_fallback(self):
        df = generate_transaction_graph(n_accounts=15, n_transactions=80, include_descriptions=True, random_state=42)
        emb = get_embedding_features(df, n_accounts=15, embedding_dim=16, use_encoder=False)
        assert emb.shape == (15, 16)

    def test_embedding_with_encoder_or_fallback(self):
        df = generate_transaction_graph(n_accounts=10, n_transactions=40, include_descriptions=True, random_state=42)
        emb = get_embedding_features(df, n_accounts=10, embedding_dim=8, use_encoder=True)
        assert emb.shape == (10, 8)


# ── Anomaly detector ──────────────────────────────────────────────────────────

class TestAnomalyDetector:
    def test_isolation_forest_fit_predict(self):
        X = np.random.RandomState(42).randn(100, 5).astype(np.float32)
        iso, scaler = fit_isolation_forest(X, contamination=0.05, random_state=42)
        pred = predict_anomalies(iso, scaler, X)
        assert pred.shape == (100,)
        assert set(pred).issubset({-1, 1})

    def test_run_transaction_anomaly_detection(self):
        df = generate_transaction_graph(n_accounts=20, n_transactions=100, random_state=42)
        out = run_transaction_anomaly_detection(df, contamination=0.1, random_state=42)
        assert "fraud_detected" in out.columns
        assert "anomaly_score" in out.columns
        assert out["fraud_detected"].isin([0, 1]).all()

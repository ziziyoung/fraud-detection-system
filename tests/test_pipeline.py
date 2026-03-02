"""
tests/test_pipeline.py
----------------------
Unit tests for data generation, preprocessing, model training, and evaluation.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data_generator import generate_transactions
from preprocessor import balance_dataset, split_features_target
from model import train_model


# ── Data Generator ────────────────────────────────────────────────────────────

class TestDataGenerator:
    def test_output_shape(self):
        df = generate_transactions(n_samples=500, fraud_ratio=0.1)
        assert len(df) == 500

    def test_fraud_count(self):
        df = generate_transactions(n_samples=1000, fraud_ratio=0.05)
        assert df["Fraud"].sum() == 50

    def test_columns_exist(self):
        df = generate_transactions()
        expected = {"TransactionAmount", "TransactionTime", "IsForeign", "IsHighRiskCountry", "Fraud"}
        assert expected.issubset(set(df.columns))

    def test_binary_labels(self):
        df = generate_transactions()
        assert set(df["Fraud"].unique()).issubset({0, 1})

    def test_reproducibility(self):
        df1 = generate_transactions(random_state=99)
        df2 = generate_transactions(random_state=99)
        pd.testing.assert_frame_equal(df1, df2)


# ── Preprocessor ──────────────────────────────────────────────────────────────

class TestPreprocessor:
    def setup_method(self):
        self.df = generate_transactions(n_samples=1000, fraud_ratio=0.05)

    def test_balanced_classes(self):
        df_balanced = balance_dataset(self.df)
        counts = df_balanced["Fraud"].value_counts()
        assert counts[0] == counts[1]

    def test_no_data_loss(self):
        df_balanced = balance_dataset(self.df)
        assert len(df_balanced) > 0

    def test_split_features_target(self):
        df_balanced = balance_dataset(self.df)
        X, y = split_features_target(df_balanced)
        assert "Fraud" not in X.columns
        assert y.name == "Fraud"
        assert len(X) == len(y)


# ── Model ─────────────────────────────────────────────────────────────────────

class TestModel:
    def setup_method(self):
        df = generate_transactions(n_samples=1000, fraud_ratio=0.05)
        df_balanced = balance_dataset(df)
        self.X, self.y = split_features_target(df_balanced)

    def test_model_trains(self):
        model, *_ = train_model(self.X, self.y)
        assert hasattr(model, "predict")

    def test_prediction_shape(self):
        model, _, X_test, _, y_test = train_model(self.X, self.y)
        preds = model.predict(X_test)
        assert len(preds) == len(y_test)

    def test_prediction_binary(self):
        model, _, X_test, _, _ = train_model(self.X, self.y)
        preds = model.predict(X_test)
        assert set(preds).issubset({0, 1})

    def test_probability_range(self):
        model, _, X_test, _, _ = train_model(self.X, self.y)
        probs = model.predict_proba(X_test)[:, 1]
        assert (probs >= 0).all() and (probs <= 1).all()

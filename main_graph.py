"""
main_graph.py
-------------
Pipeline: Fraud Detection with GraphML (GCN) + optional LLM-based feature generation.
- Generates synthetic transaction graph (accounts, edges).
- Optionally enriches node features via LLM/embedding from transaction descriptions.
- Builds PyG Data and trains GCN for node-level fraud classification.
- Optionally runs Isolation Forest on transaction-level data for anomaly scores.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import torch
import pandas as pd

from data_generator import generate_transaction_graph
from graph_builder import build_node_features, transactions_to_pyg_data
from llm_features import add_llm_features_to_transactions
from gnn_model import run_gnn_training
from anomaly_detector import run_transaction_anomaly_detection


def parse_args():
    p = argparse.ArgumentParser(
        description="Fraud Detection — GraphML (GCN) + LLM feature generation pipeline"
    )
    p.add_argument("--accounts", type=int, default=50, help="Number of accounts (nodes)")
    p.add_argument("--transactions", type=int, default=500, help="Number of transactions (edges)")
    p.add_argument("--fraud-ratio", type=float, default=0.10, help="Proportion of fraudulent accounts")
    p.add_argument("--use-llm-features", action="store_true", help="Add LLM/embedding-based node features")
    p.add_argument("--llm-dim", type=int, default=16, help="LLM feature dimension")
    p.add_argument("--epochs", type=int, default=100, help="GCN training epochs")
    p.add_argument("--hidden", type=int, default=32, help="GCN hidden dimension")
    p.add_argument("--lr", type=float, default=0.01, help="Learning rate")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--output", type=str, default="outputs", help="Output directory")
    p.add_argument("--run-anomaly", action="store_true", help="Also run Isolation Forest on transactions")
    return p.parse_args()


def main():
    args = parse_args()

    print("\n" + "=" * 60)
    print("  FRAUD DETECTION — GraphML + LLM Feature Generation")
    print("=" * 60)

    Path(args.output).mkdir(parents=True, exist_ok=True)

    # 1. Generate transaction graph data
    print("\n[Step 1/5] Generating transaction graph data...")
    trans_df = generate_transaction_graph(
        n_accounts=args.accounts,
        n_transactions=args.transactions,
        fraud_ratio=args.fraud_ratio,
        random_state=args.seed,
        include_descriptions=True,
    )
    trans_df.to_csv(f"{args.output}/transactions_graph.csv", index=False)

    # 2. Optional: LLM-based node features
    llm_features = None
    if args.use_llm_features:
        print("\n[Step 2/5] Computing LLM/embedding features per account...")
        llm_features = add_llm_features_to_transactions(
            trans_df, n_accounts=args.accounts, embedding_dim=args.llm_dim
        )
    else:
        print("\n[Step 2/5] Skipping LLM features (use --use-llm-features to enable).")

    # 3. Build PyG Data (node features = stats + optional LLM)
    print("\n[Step 3/5] Building PyG graph (nodes=accounts, edges=transactions)...")
    node_feat = build_node_features(
        trans_df, args.accounts, llm_feature_matrix=llm_features
    )
    data, account_labels = transactions_to_pyg_data(
        trans_df,
        n_accounts=args.accounts,
        node_features=node_feat,
        train_ratio=0.7,
        random_state=args.seed,
    )

    in_channels = data.x.size(1)
    print(f"  Node features dim: {in_channels} | Edges: {data.edge_index.size(1)}")

    # 4. Train GCN
    print("\n[Step 4/5] Training GCN for node classification...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, train_losses, test_accs = run_gnn_training(
        data,
        in_channels=in_channels,
        hidden_channels=args.hidden,
        num_classes=2,
        epochs=args.epochs,
        lr=args.lr,
        device=device,
    )
    final_acc = test_accs[-1] if test_accs else 0.0

    # Save model state
    torch.save(model.state_dict(), f"{args.output}/gnn_model.pt")

    # 5. Optional: Isolation Forest on transactions
    if args.run_anomaly:
        print("\n[Step 5/5] Running Isolation Forest on transaction-level features...")
        feature_cols = ["amount", "hour", "is_foreign", "is_high_risk"]
        trans_anomaly = run_transaction_anomaly_detection(
            trans_df, feature_columns=feature_cols, contamination=args.fraud_ratio, random_state=args.seed
        )
        n_detected = trans_anomaly["fraud_detected"].sum()
        print(f"  Detected {n_detected} anomalous transactions (Isolation Forest).")
        trans_anomaly.to_csv(f"{args.output}/transactions_with_anomaly_scores.csv", index=False)
    else:
        print("\n[Step 5/5] Skipping Isolation Forest (use --run-anomaly to enable).")

    print("\n" + "=" * 60)
    print(f"  Pipeline complete. GCN Test Accuracy: {final_acc:.4f}")
    print(f"  Outputs saved to: ./{args.output}/")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()

"""
main.py
-------
End-to-end pipeline entry point for the Fraud Detection System.

Usage:
    python main.py
    python main.py --samples 2000 --fraud-ratio 0.03 --output outputs/
"""

import argparse
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent / "src"))

from data_generator import generate_transactions
from preprocessor import balance_dataset, split_features_target
from model import train_model, save_model
from evaluator import evaluate


def parse_args():
    parser = argparse.ArgumentParser(description="Fraud Detection System — Logistic Regression Pipeline")
    parser.add_argument("--samples", type=int, default=1000, help="Number of transactions to simulate (default: 1000)")
    parser.add_argument("--fraud-ratio", type=float, default=0.05, help="Proportion of fraudulent transactions (default: 0.05)")
    parser.add_argument("--test-size", type=float, default=0.3, help="Test split ratio (default: 0.3)")
    parser.add_argument("--output", type=str, default="outputs", help="Directory for saved model and plots (default: outputs/)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    return parser.parse_args()


def main():
    args = parse_args()

    print("\n" + "=" * 55)
    print("        FRAUD DETECTION SYSTEM — PIPELINE START")
    print("=" * 55)

    # Ensure output directory exists
    Path(args.output).mkdir(parents=True, exist_ok=True)

    # Step 1: Generate Data
    print("\n[Step 1/4] Generating transaction data...")
    df = generate_transactions(n_samples=args.samples, fraud_ratio=args.fraud_ratio, random_state=args.seed)
    df.to_csv(f"{args.output}/transactions_raw.csv", index=False)

    # Step 2: Balance Dataset
    print("\n[Step 2/4] Balancing dataset via oversampling...")
    df_balanced = balance_dataset(df, random_state=args.seed)
    X, y = split_features_target(df_balanced)

    # Step 3: Train Model
    print("\n[Step 3/4] Training Logistic Regression model...")
    model, X_train, X_test, y_train, y_test = train_model(X, y, test_size=args.test_size, random_state=args.seed)
    save_model(model, path=f"{args.output}/model.pkl")

    # Step 4: Evaluate
    print("\n[Step 4/4] Evaluating model performance...")
    roc_score = evaluate(model, X_test, y_test, output_dir=args.output)

    print("=" * 55)
    print(f"  Pipeline complete! ROC-AUC: {roc_score:.4f}")
    print(f"  Outputs saved to: ./{args.output}/")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    main()

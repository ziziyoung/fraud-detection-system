"""
evaluator.py
------------
Evaluates model performance and generates visualizations.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)


def evaluate(model, X_test, y_test, output_dir: str = "../outputs"):
    """
    Run full evaluation suite: classification report, confusion matrix, ROC-AUC.

    Parameters
    ----------
    model : trained sklearn model
    X_test : pd.DataFrame
    y_test : pd.Series
    output_dir : str
        Directory where plots are saved.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # --- Classification Report ---
    print("\n" + "=" * 50)
    print("         CLASSIFICATION REPORT")
    print("=" * 50)
    print(classification_report(y_test, y_pred, target_names=["Not Fraud", "Fraud"]))

    # --- ROC-AUC ---
    roc_score = roc_auc_score(y_test, y_prob)
    print(f"ROC-AUC Score: {roc_score:.4f}")
    print("=" * 50 + "\n")

    # --- Confusion Matrix Plot ---
    _plot_confusion_matrix(y_test, y_pred, output_dir)

    # --- ROC Curve Plot ---
    _plot_roc_curve(y_test, y_prob, roc_score, output_dir)

    return roc_score


def _plot_confusion_matrix(y_test, y_pred, output_dir: str):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Purples",
        xticklabels=["Not Fraud", "Fraud"],
        yticklabels=["Not Fraud", "Fraud"],
        ax=ax,
    )
    ax.set_title("Confusion Matrix — Fraud Detection", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    plt.tight_layout()
    path = f"{output_dir}/confusion_matrix.png"
    fig.savefig(path, dpi=150)
    plt.close()
    print(f"[Evaluator] Confusion matrix saved → {path}")


def _plot_roc_curve(y_test, y_prob, roc_score: float, output_dir: str):
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#7B2D8B", lw=2, label=f"ROC Curve (AUC = {roc_score:.2f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1, label="Random Classifier")
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title("ROC Curve — Fraud Detection", fontsize=14, fontweight="bold", pad=12)
    ax.legend(loc="lower right")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    plt.tight_layout()
    path = f"{output_dir}/roc_curve.png"
    fig.savefig(path, dpi=150)
    plt.close()
    print(f"[Evaluator] ROC curve saved → {path}")

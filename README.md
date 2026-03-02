# Fraud Detection System

A production-style fraud detection project combining **tabular ML**, **Graph Neural Networks (GNN)**, and **LLM-based feature generation** for credit card / transaction fraud and transaction-chain analysis.

---

## Project structure

```
fraud-detection-system/
├── main.py                  # Tabular pipeline (LR + oversampling)
├── main_graph.py            # GraphML pipeline (GCN + optional LLM features + Isolation Forest)
├── requirements.txt
├── src/
│   ├── data_generator.py   # Tabular + transaction-graph synthetic data
│   ├── preprocessor.py     # Oversampling & feature/target split (tabular)
│   ├── model.py            # Logistic Regression (tabular)
│   ├── evaluator.py        # Metrics, confusion matrix, ROC (tabular)
│   ├── graph_builder.py    # Build PyG Data from transaction graph
│   ├── llm_features.py     # LLM/embedding-based node features
│   ├── gnn_model.py        # GCN for node-level fraud classification
│   └── anomaly_detector.py # Isolation Forest for anomaly scoring
├── tests/
│   └── test_pipeline.py    # Unit tests (tabular pipeline)
├── data/                    # Generated CSVs
└── outputs/                 # Models, plots, exported data
```

---

## Setup

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**Optional (for LLM-based node features):**

```bash
pip install sentence-transformers
```

Then uncomment `sentence-transformers` in `requirements.txt` if you want it as a dependency.

---

## Usage

### 1. Tabular pipeline (Logistic Regression)

Classic pipeline: generate transactions → balance classes → train LR → evaluate.

```bash
python main.py
python main.py --samples 2000 --fraud-ratio 0.03 --test-size 0.2 --output outputs/ --seed 7
```

| Flag           | Default | Description                    |
|----------------|---------|--------------------------------|
| `--samples`    | 1000    | Number of transactions         |
| `--fraud-ratio`| 0.05    | Fraction of fraudulent         |
| `--test-size`  | 0.3     | Test split                     |
| `--output`     | outputs | Output directory               |
| `--seed`       | 42      | Random seed                    |

---

### 2. GraphML pipeline (GCN + optional LLM + Isolation Forest)

Transaction **graph**: nodes = accounts, edges = transactions. Trains a **GCN** for node-level fraud classification; optionally adds **LLM/embedding** node features and runs **Isolation Forest** on transaction-level features.

```bash
# Default: GCN on transaction graph (no LLM, no Isolation Forest)
python main_graph.py

# With LLM-based node features (requires sentence-transformers)
python main_graph.py --use-llm-features

# With Isolation Forest on transaction-level features
python main_graph.py --run-anomaly

# Full pipeline
python main_graph.py --use-llm-features --run-anomaly --accounts 100 --transactions 800 --epochs 150
```

| Flag               | Default | Description                          |
|--------------------|---------|--------------------------------------|
| `--accounts`       | 50      | Number of accounts (nodes)          |
| `--transactions`   | 500     | Number of transactions (edges)      |
| `--fraud-ratio`    | 0.10    | Fraction of fraudulent accounts      |
| `--use-llm-features` | off   | Add embedding/LLM node features     |
| `--llm-dim`        | 16      | LLM feature dimension                |
| `--epochs`         | 100     | GCN training epochs                  |
| `--hidden`         | 32      | GCN hidden dimension                 |
| `--lr`             | 0.01    | Learning rate                        |
| `--run-anomaly`    | off     | Run Isolation Forest on transactions |
| `--output`         | outputs | Output directory                     |
| `--seed`           | 42      | Random seed                           |

**Outputs (graph pipeline):**

- `outputs/transactions_graph.csv` — raw transaction graph (sender, receiver, amount, description, etc.)
- `outputs/gnn_model.pt` — trained GCN state dict
- `outputs/transactions_with_anomaly_scores.csv` — if `--run-anomaly`: transaction-level anomaly scores

---

## What each pipeline does

### Tabular pipeline

1. **Data** — Synthetic transactions (amount, time, foreign, high-risk country, Fraud label).
2. **Balance** — Oversample minority (fraud) to 50/50.
3. **Model** — Logistic Regression.
4. **Eval** — Precision, recall, F1, ROC-AUC, confusion matrix, ROC curve.

### GraphML pipeline

1. **Data** — Synthetic **transaction network**: accounts as nodes, transactions as directed edges; a subset of accounts are fraudulent (their outgoing transactions are tagged).
2. **Node features** — Per-account stats (mean/std/sum amount, hour, frac foreign/high-risk) + optional **LLM/embedding** features from transaction descriptions (`llm_features.py`: sentence-transformers or keyword fallback).
3. **Graph** — PyTorch Geometric `Data`: `x`, `edge_index`, `y` (node labels), `train_mask`, `test_mask`.
4. **Model** — **GCN** (2-layer) for node classification (fraud vs normal).
5. **Optional** — **Isolation Forest** on transaction-level numeric features to flag anomalous transactions.

---

## Data engineering / ML skills covered

- **Graph ML**: transaction graph construction, PyG `Data`, GCN node classification.
- **LLM-augmented features**: text (descriptions) → embeddings → node features; fallback when no encoder.
- **Anomaly detection**: Isolation Forest on tabular transaction features.
- **Reproducibility**: seeds, train/val/test splits, saved models and CSVs.

---

## Tests

```bash
pytest tests/ -v
```

Tests target the tabular pipeline (data generation, balancing, model training). Graph pipeline can be run manually via `main_graph.py`.

---

## Tech stack

- **Python 3.8+**
- **Tabular**: scikit-learn, pandas, numpy, matplotlib, seaborn
- **Graph**: PyTorch, PyTorch Geometric, NetworkX
- **Optional**: sentence-transformers (LLM/embedding features)
- **Testing**: pytest

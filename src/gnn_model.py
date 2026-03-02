"""
gnn_model.py
------------
GCN (Graph Convolutional Network) for node-level fraud classification on transaction graphs.
"""

from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv


class GCN(torch.nn.Module):
    """Two-layer GCN for node classification (fraud vs normal)."""

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int, dropout: float = 0.3):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)


def train_gnn(
    model: torch.nn.Module,
    data: Data,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    device: torch.device,
) -> float:
    """One training step. Returns loss scalar."""
    model.train()
    optimizer.zero_grad()
    out = model(data.x, data.edge_index)
    loss = loss_fn(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()
    return loss.item()


def evaluate_gnn(
    model: torch.nn.Module,
    data: Data,
    mask: torch.Tensor,
    device: torch.device,
) -> Tuple[float, torch.Tensor]:
    """
    Accuracy and predictions on the given mask.
    Returns (accuracy, predictions).
    """
    model.eval()
    with torch.no_grad():
        out = model(data.x, data.edge_index)
        pred = out.argmax(dim=1)
        correct = (pred[mask] == data.y[mask]).sum().item()
        total = mask.sum().item()
        acc = correct / total if total > 0 else 0.0
    return acc, pred


def run_gnn_training(
    data: Data,
    in_channels: int,
    hidden_channels: int = 32,
    num_classes: int = 2,
    epochs: int = 100,
    lr: float = 0.01,
    dropout: float = 0.3,
    device: Optional[torch.device] = None,
) -> Tuple[GCN, List[float], List[float]]:
    """
    Train GCN on data and return model, train losses, and test accuracies per epoch.

    Parameters
    ----------
    data : Data
        PyG Data with x, edge_index, y, train_mask, test_mask.
    in_channels : int
        Input feature dimension.
    hidden_channels : int
        Hidden dimension.
    num_classes : int
        Output classes (2 for binary fraud).
    epochs : int
        Number of training epochs.
    lr : float
        Learning rate.
    dropout : float
        Dropout probability.
    device : torch.device, optional
        Device to use; if None, uses CUDA if available else CPU.

    Returns
    -------
    model : GCN
    train_losses : List[float]
    test_accs : List[float]
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = data.to(device)
    model = GCN(
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        out_channels=num_classes,
        dropout=dropout,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.CrossEntropyLoss()

    train_losses = []
    test_accs = []

    for epoch in range(1, epochs + 1):
        loss = train_gnn(model, data, optimizer, loss_fn, device)
        train_losses.append(loss)
        acc, _ = evaluate_gnn(model, data, data.test_mask, device)
        test_accs.append(acc)
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:03d}, Loss: {loss:.4f}, Test Accuracy: {acc:.4f}")

    return model, train_losses, test_accs

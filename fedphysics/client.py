"""
fedphysics/client.py
====================
Flower federated client representing a single detector facility.

Each PhysicsClient instance wraps a local dataset (one detector's collision
events) and exposes the Flower NumPyClient interface:

  get_parameters() - serialize local model weights for aggregation
  fit()            - run N epochs of local SGD, return updated weights + metrics
  evaluate()       - compute loss/accuracy/AUC on local validation set

The server never sees raw collision data - only averaged gradient updates
(model weight deltas) are transmitted, embodying the core privacy guarantee
of federated learning.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import flwr as fl
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from .model import (
    ParticleClassifier,
    build_model,
    get_model_parameters,
    set_model_parameters,
)
from .data import FederatedDataPartition

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Local training utilities
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: ParticleClassifier,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """
    Run one epoch of local training.

    Returns
    -------
    avg_loss : float
    accuracy : float
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(y_batch)
        preds = logits.argmax(dim=1)
        correct += (preds == y_batch).sum().item()
        total += len(y_batch)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(
    model: ParticleClassifier,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    """
    Evaluate model on a DataLoader.

    Returns dict with keys: loss, accuracy, auc_roc
    """
    model.eval()
    total_loss = 0.0
    all_probs: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    correct = 0
    total = 0

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        logits = model(X_batch)
        loss = criterion(logits, y_batch)

        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        labels = y_batch.cpu().numpy()

        total_loss += loss.item() * len(y_batch)
        preds = logits.argmax(dim=1)
        correct += (preds == y_batch).sum().item()
        total += len(y_batch)

        all_probs.append(probs)
        all_labels.append(labels)

    all_probs_np = np.concatenate(all_probs)
    all_labels_np = np.concatenate(all_labels)

    try:
        auc = roc_auc_score(all_labels_np, all_probs_np)
    except ValueError:
        auc = 0.5  # degenerate case (e.g., all same class in batch)

    return {
        "loss": total_loss / total,
        "accuracy": correct / total,
        "auc_roc": auc,
    }


# ---------------------------------------------------------------------------
# PhysicsClient - Flower NumPyClient
# ---------------------------------------------------------------------------

class PhysicsClient(fl.client.NumPyClient):
    """
    Flower federated learning client for one detector facility.

    Wraps a local ParticleClassifier and exposes the Flower interface.
    Raw collision event data never leaves this client - only model
    weight updates are sent to the federated server.

    Parameters
    ----------
    partition : FederatedDataPartition
        This client's training + validation DataLoaders.
    model_cfg : dict
        Model hyperparameters (passed to build_model).
    training_cfg : dict
        Local training hyperparameters (lr, epochs, etc.).
    device : torch.device
        CPU or CUDA device for training.
    """

    def __init__(
        self,
        partition: FederatedDataPartition,
        model_cfg: Dict,
        training_cfg: Dict,
        device: Optional[torch.device] = None,
    ):
        self.partition = partition
        self.model_cfg = model_cfg
        self.training_cfg = training_cfg
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.name = partition.name

        # Build a fresh local model
        self.model = build_model(model_cfg).to(self.device)
        self.criterion = nn.CrossEntropyLoss()

        logger.debug("PhysicsClient[%s] initialized on %s", self.name, self.device)

    # --- Flower interface ---

    def get_parameters(self, config: Dict) -> List[np.ndarray]:
        """Return current local model parameters (serialized as NumPy arrays)."""
        return get_model_parameters(self.model)

    def fit(
        self, parameters: List[np.ndarray], config: Dict
    ) -> Tuple[List[np.ndarray], int, Dict]:
        """
        Receive global model weights -> run local training -> return updated weights.

        Parameters
        ----------
        parameters : list of np.ndarray
            Global (server-aggregated) model weights from this round.
        config : dict
            Round-specific config from the server (e.g., current_round).

        Returns
        -------
        updated_parameters : list of np.ndarray
        num_examples : int
            Number of training samples used (for weighted FedAvg).
        metrics : dict
            Local training metrics for server-side logging.
        """
        # 1. Overwrite local model with global weights
        set_model_parameters(self.model, parameters)

        # 2. Local training setup
        lr = self.training_cfg.get("learning_rate", 1e-3)
        wd = self.training_cfg.get("weight_decay", 1e-4)
        local_epochs = self.training_cfg.get("local_epochs", 5)

        optimizer = Adam(self.model.parameters(), lr=lr, weight_decay=wd)
        scheduler = CosineAnnealingLR(optimizer, T_max=local_epochs)

        # 3. Run local epochs
        epoch_losses, epoch_accs = [], []
        for epoch in range(local_epochs):
            loss, acc = train_one_epoch(
                self.model,
                self.partition.train_loader,
                optimizer,
                self.criterion,
                self.device,
            )
            scheduler.step()
            epoch_losses.append(loss)
            epoch_accs.append(acc)

        round_num = config.get("current_round", "?")
        logger.info(
            "  [%s] Round %s - local train: loss=%.4f, acc=%.4f",
            self.name, round_num, epoch_losses[-1], epoch_accs[-1],
        )

        return (
            get_model_parameters(self.model),
            self.partition.n_train,
            {
                "train_loss": float(epoch_losses[-1]),
                "train_accuracy": float(epoch_accs[-1]),
                "client_name": self.name,
            },
        )

    def evaluate(
        self, parameters: List[np.ndarray], config: Dict
    ) -> Tuple[float, int, Dict]:
        """
        Receive global model weights -> evaluate on local validation set.

        Returns
        -------
        loss : float
        num_examples : int
        metrics : dict
        """
        set_model_parameters(self.model, parameters)

        metrics = evaluate(
            self.model,
            self.partition.val_loader,
            self.criterion,
            self.device,
        )

        logger.info(
            "  [%s] val: loss=%.4f | acc=%.4f | AUC=%.4f",
            self.name, metrics["loss"], metrics["accuracy"], metrics["auc_roc"],
        )

        return (
            metrics["loss"],
            self.partition.n_val,
            {
                "accuracy": metrics["accuracy"],
                "auc_roc": metrics["auc_roc"],
                "client_name": self.name,
            },
        )


# ---------------------------------------------------------------------------
# Client factory (used by fl.simulation.start_simulation)
# ---------------------------------------------------------------------------

def make_client_fn(
    partitions: List[FederatedDataPartition],
    model_cfg: Dict,
    training_cfg: Dict,
) -> fl.client.ClientFn:
    """
    Returns a Flower-compatible client_fn suitable for fl.simulation.

    The returned function maps client_id string -> PhysicsClient.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def client_fn(client_id: str) -> fl.client.Client:
        cid = int(client_id)
        client = PhysicsClient(
            partition=partitions[cid],
            model_cfg=model_cfg,
            training_cfg=training_cfg,
            device=device,
        )
        return client.to_client()

    return client_fn

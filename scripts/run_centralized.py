"""
scripts/run_centralized.py
==========================
Centralized training baseline for comparison with FedPhysics.

Pools all client data and trains the same ParticleClassifier architecture
on the full dataset. This represents the "upper bound" performance achievable
if all detector facilities shared their raw collision data - which is exactly
what federated learning aims to avoid.

Usage
-----
    python scripts/run_centralized.py [--config configs/default.yaml]

Output
------
  results/centralized_model.pt        - Trained centralized model
  results/centralized_metrics.json    - Training/test metrics per epoch
  results/plots/                      - Learning curves
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fedphysics.data import PhysicsDataPartitioner
from fedphysics.model import build_model
from fedphysics.client import train_one_epoch, evaluate as evaluate_model
from fedphysics.utils import load_config, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FedPhysics - Centralized Baseline")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    setup_logging(log_file="results/centralized.log")
    logger = logging.getLogger(__name__)

    epochs = args.epochs or cfg["centralized"]["epochs"]

    logger.info("=" * 60)
    logger.info("FedPhysics - Centralized Training Baseline")
    logger.info("=" * 60)
    logger.info("  Architecture  : ParticleClassifier (same as federated)")
    logger.info("  Training mode : Pooled (all clients' data combined)")
    logger.info("  Epochs        : %d", epochs)
    logger.info("=" * 60)

    # Generate and partition data (same seed as federated run)
    logger.info("Preparing data...")
    partitioner = PhysicsDataPartitioner(
        n_samples=cfg["data"]["n_samples"],
        n_clients=cfg["data"]["n_clients"],
        client_signal_fractions=cfg["data"]["client_signal_fractions"],
        test_split=cfg["data"]["test_split"],
        val_split=cfg["data"]["val_split"],
        batch_size=cfg["data"]["batch_size"],
        random_seed=cfg["data"]["random_seed"],
    )

    # Pool all client training data
    train_loader = partitioner.get_all_train_loader()
    test_loader = partitioner.get_test_loader()

    # Build model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg["model"]).to(device)
    logger.info("Model parameters: %d", model.count_parameters())

    optimizer = Adam(
        model.parameters(),
        lr=cfg["centralized"]["learning_rate"],
        weight_decay=cfg["centralized"]["weight_decay"],
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    # Training loop
    os.makedirs(cfg["output"]["results_dir"], exist_ok=True)
    os.makedirs(os.path.join(cfg["output"]["results_dir"], "plots"), exist_ok=True)

    history = {
        "epochs": [],
        "train_loss": [],
        "train_accuracy": [],
        "test_loss": [],
        "test_accuracy": [],
        "test_auc_roc": [],
    }

    best_auc = 0.0
    t0 = time.time()

    for epoch in tqdm(range(1, epochs + 1), desc="Centralized training"):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        scheduler.step()

        test_metrics = evaluate_model(model, test_loader, criterion, device)

        history["epochs"].append(epoch)
        history["train_loss"].append(float(train_loss))
        history["train_accuracy"].append(float(train_acc))
        history["test_loss"].append(float(test_metrics["loss"]))
        history["test_accuracy"].append(float(test_metrics["accuracy"]))
        history["test_auc_roc"].append(float(test_metrics["auc_roc"]))

        if epoch % 10 == 0 or epoch == 1:
            logger.info(
                "  Epoch %3d/%d | train: loss=%.4f acc=%.4f | test: loss=%.4f acc=%.4f AUC=%.4f",
                epoch, epochs,
                train_loss, train_acc,
                test_metrics["loss"], test_metrics["accuracy"], test_metrics["auc_roc"],
            )

        if test_metrics["auc_roc"] > best_auc:
            best_auc = test_metrics["auc_roc"]
            torch.save(model.state_dict(), "results/centralized_model.pt")

    elapsed = time.time() - t0

    # Save metrics
    metrics_path = "results/centralized_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(history, f, indent=2)

    logger.info("=" * 60)
    logger.info("CENTRALIZED RESULTS")
    logger.info("  Best test accuracy : %.2f%%", max(history["test_accuracy"]) * 100)
    logger.info("  Best test AUC-ROC  : %.4f", best_auc)
    logger.info("  Training time      : %.1fs", elapsed)
    logger.info("  Metrics saved      : %s", metrics_path)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()

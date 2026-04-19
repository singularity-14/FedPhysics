"""
scripts/run_federated.py
========================
FedPhysics - Federated Training Simulation.

Implements the FedAvg algorithm (McMahan et al., 2017) from scratch,
simulating 3 LHC detector facilities (ATLAS, CMS, LHCb) in-process.
No networking or Ray required - clients run sequentially within one process.

This manual implementation demonstrates a deeper understanding of federated
learning mechanics than using a framework black-box, and is directly
inspectable for interview/code-review purposes.

Algorithm (per round):
  1. Broadcast global weights to all K clients
  2. Each client k: LocalSGD(w_global, D_k) -> return Δw_k
  3. Server: w_global ← Σ_k (n_k/n) · Δw_k  (weighted FedAvg)
  4. Evaluate global model on held-out test set

Usage
-----
    python scripts/run_federated.py [--config configs/default.yaml] [--rounds N]

Output
------
  results/global_model.pt   - Final global model weights
  results/metrics.json      - Per-round training / evaluation metrics
  results/plots/            - Training curves and evaluation plots
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fedphysics.data import PhysicsDataPartitioner, DETECTOR_NAMES
from fedphysics.model import build_model, get_model_parameters, set_model_parameters
from fedphysics.client import PhysicsClient
from fedphysics.utils import load_config, setup_logging, plot_training_curves, plot_client_metrics
from fedphysics.client import evaluate as evaluate_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FedPhysics - Federated Training")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def fedavg_aggregate(
    client_weights: List[List[np.ndarray]],
    client_sizes: List[int],
) -> List[np.ndarray]:
    """
    FedAvg weighted aggregation.

    w_global = Σ_k (n_k / n) · w_k

    Parameters
    ----------
    client_weights : list of parameter lists (one per client)
    client_sizes   : list of training set sizes (for weighting)

    Returns
    -------
    Aggregated parameters as list of np.ndarray
    """
    total = sum(client_sizes)
    aggregated = []
    for layer_idx in range(len(client_weights[0])):
        layer_agg = np.zeros_like(client_weights[0][layer_idx], dtype=np.float64)
        for k, weights in enumerate(client_weights):
            layer_agg += (client_sizes[k] / total) * weights[layer_idx].astype(np.float64)
        aggregated.append(layer_agg.astype(np.float32))
    return aggregated


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    log_level = logging.DEBUG if args.verbose else logging.INFO
    os.makedirs(cfg["output"]["results_dir"], exist_ok=True)
    setup_logging(level=log_level, log_file="results/federated.log")
    logger = logging.getLogger(__name__)

    num_rounds = args.rounds or cfg["federated"]["num_rounds"]
    n_clients = cfg["data"]["n_clients"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info("=" * 60)
    logger.info(" FedPhysics - Federated Learning Simulation")
    logger.info("=" * 60)
    logger.info("  Detector facilities : %d (%s)", n_clients, ", ".join(DETECTOR_NAMES))
    logger.info("  Federated rounds    : %d", num_rounds)
    logger.info("  Local epochs/round  : %d", cfg["training"]["local_epochs"])
    logger.info("  Total events        : %d", cfg["data"]["n_samples"])
    logger.info("  Device              : %s", device)
    logger.info("=" * 60)

    # -----------------------------------------------------------------------
    # 1. Data
    # -----------------------------------------------------------------------
    logger.info("[1/4] Generating physics data and partitioning across detectors...")
    partitioner = PhysicsDataPartitioner(
        n_samples=cfg["data"]["n_samples"],
        n_clients=n_clients,
        client_signal_fractions=cfg["data"]["client_signal_fractions"],
        test_split=cfg["data"]["test_split"],
        val_split=cfg["data"]["val_split"],
        batch_size=cfg["data"]["batch_size"],
        random_seed=cfg["data"]["random_seed"],
    )
    print(partitioner.summary())
    test_loader = partitioner.get_test_loader()

    # -----------------------------------------------------------------------
    # 2. Instantiate clients + global model
    # -----------------------------------------------------------------------
    logger.info("[2/4] Building clients and global model...")
    clients = []
    for i in range(n_clients):
        client = PhysicsClient(
            partition=partitioner.get_partition(i),
            model_cfg=cfg["model"],
            training_cfg=cfg["training"],
            device=device,
        )
        clients.append(client)
        logger.info("  Client [%s]: %d train events, signal=%.0f%%",
                    client.name,
                    client.partition.n_train,
                    client.partition.signal_fraction * 100)

    # Global model (server-side, for evaluation)
    global_model = build_model(cfg["model"]).to(device)
    criterion = nn.CrossEntropyLoss()
    logger.info("  Global model: %d parameters", global_model.count_parameters())

    # Initialize global weights
    global_params = get_model_parameters(global_model)

    # -----------------------------------------------------------------------
    # 3. Federated training loop
    # -----------------------------------------------------------------------
    logger.info("[3/4] Starting FedAvg training loop...")
    history: Dict = {
        "rounds": [],
        "global_loss": [],
        "global_accuracy": [],
        "global_auc_roc": [],
        "fit_metrics": [],
        "eval_metrics": [],
    }

    t0 = time.time()

    for round_num in range(1, num_rounds + 1):
        logger.info("\n--- Round %d/%d ---", round_num, num_rounds)

        # --- Fit phase: all clients train on local data ---
        round_weights, round_sizes, round_fit_metrics = [], [], []
        for client in clients:
            updated_params, n_train, fit_info = client.fit(
                parameters=copy.deepcopy(global_params),
                config={"current_round": round_num},
            )
            round_weights.append(updated_params)
            round_sizes.append(n_train)
            round_fit_metrics.append({
                "client_name": client.name,
                "num_examples": n_train,
                **fit_info,
            })

        # --- Aggregation: FedAvg ---
        global_params = fedavg_aggregate(round_weights, round_sizes)

        # Update server-side global model for evaluation
        set_model_parameters(global_model, global_params)

        # --- Evaluate phase: all clients evaluate using global weights ---
        round_eval_metrics = []
        for client in clients:
            val_loss, n_val, eval_info = client.evaluate(
                parameters=copy.deepcopy(global_params),
                config={"current_round": round_num},
            )
            round_eval_metrics.append({
                "client_name": client.name,
                "num_examples": n_val,
                "loss": val_loss,
                **eval_info,
            })

        # --- Global test set evaluation ---
        global_metrics = evaluate_model(global_model, test_loader, criterion, device)
        history["rounds"].append(round_num)
        history["global_loss"].append(global_metrics["loss"])
        history["global_accuracy"].append(global_metrics["accuracy"])
        history["global_auc_roc"].append(global_metrics["auc_roc"])
        history["fit_metrics"].append({"round": round_num, "clients": round_fit_metrics})
        history["eval_metrics"].append({"round": round_num, "clients": round_eval_metrics})

        logger.info(
            "  > [GLOBAL] loss=%.4f | acc=%.2f%% | AUC=%.4f",
            global_metrics["loss"],
            global_metrics["accuracy"] * 100,
            global_metrics["auc_roc"],
        )

    elapsed = time.time() - t0
    logger.info("\nFederated training complete in %.1fs (%.1fs/round)",
                elapsed, elapsed / num_rounds)

    # -----------------------------------------------------------------------
    # 4. Save results
    # -----------------------------------------------------------------------
    logger.info("[4/4] Saving results and generating plots...")

    plots_dir = os.path.join(cfg["output"]["results_dir"], "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # Save metrics
    metrics_path = cfg["output"]["metrics_save_path"]
    with open(metrics_path, "w") as f:
        json.dump(history, f, indent=2)
    logger.info("  Metrics -> %s", metrics_path)

    # Save global model
    model_path = cfg["output"]["model_save_path"]
    torch.save(global_model.state_dict(), model_path)
    logger.info("  Global model -> %s", model_path)

    # Plots
    try:
        plot_training_curves(
            federated_metrics_path=metrics_path,
            centralized_metrics_path="results/centralized_metrics.json",
            save_dir=plots_dir,
        )
        plot_client_metrics(metrics_path=metrics_path, save_dir=plots_dir)
        logger.info("  Plots -> %s/", plots_dir)
    except Exception as e:
        logger.warning("Plot generation error: %s", e)

    # -----------------------------------------------------------------------
    # 5. Final summary
    # -----------------------------------------------------------------------
    if history["global_accuracy"]:
        best_idx = int(np.argmax(history["global_accuracy"]))
        logger.info("\n" + "=" * 60)
        logger.info(" FINAL RESULTS")
        logger.info("=" * 60)
        logger.info("  Best accuracy  : %.2f%%  (round %d)",
                    history["global_accuracy"][best_idx] * 100,
                    history["rounds"][best_idx])
        logger.info("  Final accuracy : %.2f%%", history["global_accuracy"][-1] * 100)
        logger.info("  Best AUC-ROC   : %.4f", max(history["global_auc_roc"]))
        logger.info("  Final AUC-ROC  : %.4f", history["global_auc_roc"][-1])
        logger.info("  Training time  : %.1fs", elapsed)
        logger.info("=" * 60)


if __name__ == "__main__":
    main()

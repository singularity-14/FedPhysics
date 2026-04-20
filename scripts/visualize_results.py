"""
scripts/visualize_results.py
============================
Generate all result visualizations from saved metrics.

Produces:
  - results/plots/training_curves.png   - Federated vs centralized accuracy + AUC
  - results/plots/client_accuracy.png   - Per-detector validation accuracy
  - results/plots/roc_curves.png        - ROC curves per detector + global model
  - results/plots/confusion_matrix.png  - Normalized confusion matrix
  - results/plots/feature_distributions.png - Key physics feature histograms

Usage
-----
    python scripts/visualize_results.py [--config configs/default.yaml]
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fedphysics.data import PhysicsDataPartitioner, FEATURE_NAMES
from fedphysics.model import build_model, set_model_parameters
from fedphysics.client import evaluate as evaluate_model
from fedphysics.utils import (
    load_config,
    setup_logging,
    plot_training_curves,
    plot_client_metrics,
    plot_roc_curves,
    plot_confusion_matrix,
    plot_feature_distributions,
)
import torch.nn as nn


def collect_predictions(model, loader, device):
    """Gather all predictions and labels from a DataLoader."""
    model.eval()
    all_probs, all_labels, all_preds = [], [], []
    with torch.no_grad():
        for X, y in loader:
            logits = model(X.to(device))
            probs = torch.softmax(logits, dim=1)[:, 1]
            preds = logits.argmax(dim=1)
            all_probs.append(probs.cpu().numpy())
            all_labels.append(y.numpy())
            all_preds.append(preds.cpu().numpy())
    return (
        np.concatenate(all_labels),
        np.concatenate(all_probs),
        np.concatenate(all_preds),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FedPhysics - Visualize Results")
    parser.add_argument("--config", default="configs/default.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    setup_logging()
    logger = logging.getLogger(__name__)

    plots_dir = os.path.join(cfg["output"]["results_dir"], "plots")
    os.makedirs(plots_dir, exist_ok=True)

    logger.info("Generating result visualizations...")

    # -----------------------------------------------------------------------
    # 1. Training curves (requires metrics JSON)
    # -----------------------------------------------------------------------
    metrics_path = cfg["output"]["metrics_save_path"]
    if os.path.exists(metrics_path):
        plot_training_curves(
            federated_metrics_path=metrics_path,
            centralized_metrics_path="results/centralized_metrics.json",
            save_dir=plots_dir,
        )
        plot_client_metrics(metrics_path=metrics_path, save_dir=plots_dir)
        logger.info("  ✓ Training curves generated")
    else:
        logger.warning("  ✗ Metrics file not found: %s (run federated training first)", metrics_path)

    # -----------------------------------------------------------------------
    # 2. ROC curves + confusion matrix (requires saved global model)
    # -----------------------------------------------------------------------
    model_path = cfg["output"]["model_save_path"]
    if os.path.exists(model_path):
        device = torch.device("cpu")
        global_model = build_model(cfg["model"]).to(device)
        global_model.load_state_dict(torch.load(model_path, map_location=device))
        global_model.eval()
        criterion = nn.CrossEntropyLoss()

        # Regenerate data (same seed = same split)
        partitioner = PhysicsDataPartitioner(
            n_samples=cfg["data"]["n_samples"],
            n_clients=cfg["data"]["n_clients"],
            client_signal_fractions=cfg["data"]["client_signal_fractions"],
            test_split=cfg["data"]["test_split"],
            val_split=cfg["data"]["val_split"],
            batch_size=cfg["data"]["batch_size"],
            random_seed=cfg["data"]["random_seed"],
        )
        test_loader = partitioner.get_test_loader()

        # Global model ROC
        y_true_g, y_score_g, y_pred_g = collect_predictions(global_model, test_loader, device)
        model_outputs = {"Global": {"y_true": y_true_g, "y_score": y_score_g}}

        # Per-client validation ROC
        for i, name in enumerate(["ATLAS", "CMS", "LHCb"]):
            partition = partitioner.get_partition(i)
            y_true_c, y_score_c, _ = collect_predictions(global_model, partition.val_loader, device)
            model_outputs[name] = {"y_true": y_true_c, "y_score": y_score_c}

        plot_roc_curves(model_outputs, save_dir=plots_dir)
        plot_confusion_matrix(y_true_g, y_pred_g, save_dir=plots_dir)
        logger.info("  ✓ ROC curves and confusion matrix generated")
    else:
        logger.warning("  ✗ Global model not found: %s (run federated training first)", model_path)

    # -----------------------------------------------------------------------
    # 3. Feature distributions (always available)
    # -----------------------------------------------------------------------
    import pandas as pd
    import numpy as np
    from fedphysics.data import download_higgs_data

    filepath = download_higgs_data()
    df = pd.read_csv(filepath, header=None, nrows=50000)
    y_all = df.iloc[:, 0].values.astype(np.int64)
    X_all = df.iloc[:, 1:].values.astype(np.float32)

    X_sig = X_all[y_all == 1][:5000]
    X_bkg = X_all[y_all == 0][:5000]
    
    plot_feature_distributions(X_sig, X_bkg, FEATURE_NAMES, save_dir=plots_dir)
    logger.info("  ✓ Feature distributions generated")

    logger.info("All plots saved to %s/", plots_dir)
    logger.info("=" * 60)
    logger.info("Plots generated:")
    for f in os.listdir(plots_dir):
        if f.endswith(".png"):
            logger.info("  %s/%s", plots_dir, f)


if __name__ == "__main__":
    main()

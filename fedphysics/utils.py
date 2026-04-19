"""
fedphysics/utils.py
===================
Utility functions: configuration loading, logging setup, plotting helpers.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import yaml
# Delay heavy plotting/ML imports to function scope for API performance
# matplotlib, seaborn, sklearn are NOT needed for inference config loading.

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Aesthetic configuration
# ---------------------------------------------------------------------------

PALETTE = {
    "ATLAS":       "#E63946",   # Red
    "CMS":         "#2196F3",   # Blue
    "LHCb":        "#4CAF50",   # Green
    "Federated":   "#FF9800",   # Orange
    "Centralized": "#9C27B0",   # Purple
}

PLOT_STYLE = {
    "figure.facecolor": "#0D1117",
    "axes.facecolor":   "#161B22",
    "axes.edgecolor":   "#30363D",
    "axes.labelcolor":  "#C9D1D9",
    "xtick.color":      "#C9D1D9",
    "ytick.color":      "#C9D1D9",
    "text.color":       "#C9D1D9",
    "grid.color":       "#21262D",
    "grid.linestyle":   "--",
    "grid.alpha":       0.5,
    "legend.facecolor": "#161B22",
    "legend.edgecolor": "#30363D",
    "legend.labelcolor":"#C9D1D9",
    "font.family":      "monospace",
}


def apply_cern_style() -> None:
    """Apply a dark CERN-inspired matplotlib style."""
    import matplotlib.pyplot as plt
    plt.rcParams.update(PLOT_STYLE)
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_config(config_path: str = "configs/default.yaml") -> Dict:
    """Load YAML configuration file."""
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    logger.debug("Loaded config from %s", config_path)
    return cfg


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(level: int = logging.INFO, log_file: Optional[str] = None) -> None:
    """Configure root logger with console (and optional file) handler."""
    handlers: List[logging.Handler] = [logging.StreamHandler()]
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s - %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
    )
    # Suppress noisy third-party loggers
    logging.getLogger("flwr").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_training_curves(
    federated_metrics_path: str,
    centralized_metrics_path: Optional[str] = None,
    save_dir: str = "results/plots",
) -> None:
    """
    Plot federated vs centralized training curves.

    Shows global test accuracy and AUC-ROC across federated rounds,
    with the centralized baseline drawn as a horizontal reference line.
    """
    import matplotlib.pyplot as plt
    apply_cern_style()
    os.makedirs(save_dir, exist_ok=True)

    with open(federated_metrics_path) as f:
        fed = json.load(f)

    rounds = fed.get("rounds", [])
    fed_acc = fed.get("global_accuracy", [])
    fed_auc = fed.get("global_auc_roc", [])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        "FedPhysics - Federated Training on LHC Collision Data",
        fontsize=14, fontweight="bold", y=1.02,
    )

    # --- Accuracy ---
    ax = axes[0]
    ax.plot(rounds, [a * 100 for a in fed_acc],
            color=PALETTE["Federated"], linewidth=2.5,
            marker="o", markersize=4, label="FedAvg (global test)")

    if centralized_metrics_path and os.path.exists(centralized_metrics_path):
        with open(centralized_metrics_path) as f:
            cen = json.load(f)
        best_cen_acc = max(cen.get("test_accuracy", [0]))
        ax.axhline(
            best_cen_acc * 100,
            color=PALETTE["Centralized"], linewidth=2.0, linestyle="--",
            label=f"Centralized baseline ({best_cen_acc*100:.1f}%)",
        )

    ax.set_xlabel("Federated Round", fontsize=11)
    ax.set_ylabel("Accuracy (%)", fontsize=11)
    ax.set_title("Classification Accuracy", fontsize=12)
    ax.grid(True, alpha=0.4)
    ax.legend(fontsize=10)

    # --- AUC-ROC ---
    ax = axes[1]
    ax.plot(rounds, fed_auc,
            color=PALETTE["Federated"], linewidth=2.5,
            marker="s", markersize=4, label="FedAvg (global test)")

    if centralized_metrics_path and os.path.exists(centralized_metrics_path):
        with open(centralized_metrics_path) as f:
            cen = json.load(f)
        best_cen_auc = max(cen.get("test_auc_roc", [0]))
        ax.axhline(
            best_cen_auc,
            color=PALETTE["Centralized"], linewidth=2.0, linestyle="--",
            label=f"Centralized baseline (AUC={best_cen_auc:.3f})",
        )

    ax.set_xlabel("Federated Round", fontsize=11)
    ax.set_ylabel("AUC-ROC", fontsize=11)
    ax.set_title("Signal/Background Discrimination (AUC-ROC)", fontsize=12)
    ax.grid(True, alpha=0.4)
    ax.legend(fontsize=10)

    plt.tight_layout()
    out_path = os.path.join(save_dir, "training_curves.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight",
                facecolor=PLOT_STYLE["figure.facecolor"])
    plt.close()
    logger.info("Saved training curves -> %s", out_path)


def plot_client_metrics(
    metrics_path: str,
    save_dir: str = "results/plots",
) -> None:
    """
    Plot per-client validation accuracy across federated rounds.
    Each detector facility (ATLAS, CMS, LHCb) is shown separately.
    """
    import matplotlib.pyplot as plt
    apply_cern_style()
    os.makedirs(save_dir, exist_ok=True)

    with open(metrics_path) as f:
        data = json.load(f)

    eval_metrics = data.get("eval_metrics", [])
    if not eval_metrics:
        logger.warning("No eval_metrics found in %s", metrics_path)
        return

    # Collect per-client accuracy across rounds
    client_accs: Dict[str, List[float]] = {name: [] for name in ["ATLAS", "CMS", "LHCb"]}
    rounds_list = []

    for round_data in eval_metrics:
        rounds_list.append(round_data["round"])
        for client_data in round_data.get("clients", []):
            name = client_data.get("client_name", "Unknown")
            if name in client_accs:
                client_accs[name].append(client_data.get("accuracy", 0.0))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_title(
        "Per-Detector Validation Accuracy During Federated Training",
        fontsize=13, fontweight="bold",
    )

    for name, accs in client_accs.items():
        if accs:
            ax.plot(rounds_list[:len(accs)], [a * 100 for a in accs],
                    color=PALETTE[name], linewidth=2.0,
                    marker="o", markersize=4, label=name)

    ax.set_xlabel("Federated Round", fontsize=11)
    ax.set_ylabel("Validation Accuracy (%)", fontsize=11)
    ax.grid(True, alpha=0.4)
    ax.legend(fontsize=11, title="Detector Facility")

    plt.tight_layout()
    out_path = os.path.join(save_dir, "client_accuracy.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight",
                facecolor=PLOT_STYLE["figure.facecolor"])
    plt.close()
    logger.info("Saved client accuracy plot -> %s", out_path)


def plot_roc_curves(
    model_outputs: Dict[str, Dict[str, np.ndarray]],
    save_dir: str = "results/plots",
) -> None:
    """
    Plot ROC curves for each detector facility + global model.

    Parameters
    ----------
    model_outputs : dict
        Keys: detector names + "Global". Values: dicts with 'y_true', 'y_score'.
    """
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, auc
    apply_cern_style()
    os.makedirs(save_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.set_title("ROC Curves - Signal vs Background Classification", fontsize=13, fontweight="bold")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, linewidth=1, label="Random classifier")

    for name, arrays in model_outputs.items():
        fpr, tpr, _ = roc_curve(arrays["y_true"], arrays["y_score"])
        roc_auc = auc(fpr, tpr)
        color = PALETTE.get(name, "#FFFFFF")
        lw = 3.0 if name == "Global" else 1.5
        ls = "-" if name == "Global" else "--"
        ax.plot(fpr, tpr, color=color, linewidth=lw, linestyle=ls,
                label=f"{name} (AUC = {roc_auc:.3f})")

    ax.set_xlabel("False Positive Rate (Background mis-ID rate)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Signal efficiency)", fontsize=11)
    ax.grid(True, alpha=0.4)
    ax.legend(fontsize=10, loc="lower right")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])

    plt.tight_layout()
    out_path = os.path.join(save_dir, "roc_curves.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight",
                facecolor=PLOT_STYLE["figure.facecolor"])
    plt.close()
    logger.info("Saved ROC curves -> %s", out_path)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_dir: str = "results/plots",
    title: str = "Global Model - Confusion Matrix",
) -> None:
    """Plot normalized confusion matrix for the final global model."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import confusion_matrix
    apply_cern_style()
    os.makedirs(save_dir, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred, normalize="true")
    labels = ["Background (QCD)", "Signal (H->WW)"]

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt=".2%", cmap="Blues",
        xticklabels=labels, yticklabels=labels,
        ax=ax, linewidths=0.5,
        annot_kws={"size": 13, "weight": "bold"},
    )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=15)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_xlabel("Predicted Label", fontsize=11)

    plt.tight_layout()
    out_path = os.path.join(save_dir, "confusion_matrix.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight",
                facecolor=PLOT_STYLE["figure.facecolor"])
    plt.close()
    logger.info("Saved confusion matrix -> %s", out_path)


def plot_feature_distributions(
    X_sig: np.ndarray,
    X_bkg: np.ndarray,
    feature_names: List[str],
    save_dir: str = "results/plots",
    n_features_to_plot: int = 8,
) -> None:
    """Plot distributions of key physics features for signal vs background."""
    import matplotlib.pyplot as plt
    apply_cern_style()
    os.makedirs(save_dir, exist_ok=True)

    n = min(n_features_to_plot, len(feature_names))
    ncols = 4
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(16, nrows * 3.5))
    fig.suptitle(
        "Physics Feature Distributions: Signal (H->WW) vs Background (QCD)",
        fontsize=14, fontweight="bold",
    )
    axes = axes.flatten()

    for i in range(n):
        ax = axes[i]
        ax.hist(X_sig[:, i], bins=50, density=True, alpha=0.7,
                color=PALETTE["Federated"], label="Signal (H->WW)", histtype="stepfilled")
        ax.hist(X_bkg[:, i], bins=50, density=True, alpha=0.5,
                color=PALETTE["CMS"], label="Background (QCD)", histtype="step", linewidth=2.0)
        ax.set_title(feature_names[i], fontsize=9)
        ax.set_xlabel("Value", fontsize=8)
        ax.tick_params(labelsize=8)
        if i == 0:
            ax.legend(fontsize=8)

    # Hide unused axes
    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()
    out_path = os.path.join(save_dir, "feature_distributions.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight",
                facecolor=PLOT_STYLE["figure.facecolor"])
    plt.close()
    logger.info("Saved feature distributions -> %s", out_path)

"""
fedphysics/server.py
====================
Custom Flower federated averaging strategy for FedPhysics.

Extends Flower's built-in FedAvg with:
  - Per-round metric logging (loss, accuracy, AUC-ROC per client)
  - Global model evaluation on a held-out test set each round
  - Metrics persistence to JSON for downstream plotting
  - Configurable minimum client thresholds

FedAvg Algorithm (McMahan et al., 2017)
----------------------------------------
At each communication round t:
  1. Server broadcasts global weights w_t to K selected clients
  2. Each client k computes: Δw_k = LocalSGD(w_t, D_k)
  3. Server aggregates: w_{t+1} = Σ_k (n_k / n) · Δw_k
     where n_k = |D_k| and n = Σ n_k (weighted average by dataset size)

This weighted aggregation means clients with more data have proportionally
greater influence on the global model - useful when detector facilities
have different event rates.

References
----------
McMahan, B., et al. (2017). Communication-Efficient Learning of Deep Networks
from Decentralized Data. AISTATS 2017. https://arxiv.org/abs/1602.05629
"""

from __future__ import annotations

import json
import logging
import os
from typing import Callable, Dict, List, Optional, Tuple, Union

import flwr as fl
import numpy as np
import torch
import torch.nn as nn
from flwr.common import (
    EvaluateIns,
    EvaluateRes,
    FitIns,
    FitRes,
    MetricsAggregationFn,
    NDArrays,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.client_manager import ClientManager
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg
from torch.utils.data import DataLoader

from .model import ParticleClassifier, build_model, set_model_parameters
from .client import evaluate as evaluate_model

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Metrics aggregation helpers
# ---------------------------------------------------------------------------

def weighted_average(metrics: List[Tuple[int, Dict]]) -> Dict:
    """
    Compute weighted average of per-client metrics.

    Parameters
    ----------
    metrics : list of (num_examples, metrics_dict)
        As returned by Flower's evaluate() calls.

    Returns
    -------
    Aggregated metrics dict with weighted averages.
    """
    total = sum(n for n, _ in metrics)
    if total == 0:
        return {}

    agg_keys = [k for k in metrics[0][1].keys() if isinstance(metrics[0][1][k], (int, float))]
    aggregated = {}
    for key in agg_keys:
        aggregated[key] = sum(n * m[key] for n, m in metrics) / total
    return aggregated


# ---------------------------------------------------------------------------
# Custom FedAvg strategy
# ---------------------------------------------------------------------------

class FedAvgPhysics(FedAvg):
    """
    FedAvg with physics-aware logging and global evaluation.

    Extends Flower's FedAvg to:
      1. Log per-client and aggregated metrics each round
      2. Evaluate the global model on a shared test set each round
      3. Save a complete metrics history to JSON

    Parameters
    ----------
    test_loader : DataLoader
        Global held-out test set (not seen by any client).
    model_cfg : dict
        Model config to reconstruct global model for evaluation.
    results_dir : str
        Directory to save metrics JSON.
    **kwargs
        Passed directly to FedAvg (fraction_fit, min_fit_clients, etc.).
    """

    def __init__(
        self,
        test_loader: DataLoader,
        model_cfg: Dict,
        results_dir: str = "results",
        **kwargs,
    ):
        # Inject weighted metric aggregation
        kwargs.setdefault("evaluate_metrics_aggregation_fn", weighted_average)
        kwargs.setdefault("fit_metrics_aggregation_fn", weighted_average)
        super().__init__(**kwargs)

        self.test_loader = test_loader
        self.results_dir = results_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Build a reference global model for server-side evaluation
        self._global_model: ParticleClassifier = build_model(model_cfg).to(self.device)
        self._criterion = nn.CrossEntropyLoss()

        # Metrics history - saved to JSON at end of training
        self.history: Dict[str, List] = {
            "rounds": [],
            "global_loss": [],
            "global_accuracy": [],
            "global_auc_roc": [],
            "fit_metrics": [],
            "eval_metrics": [],
        }

        os.makedirs(results_dir, exist_ok=True)
        logger.info("FedAvgPhysics strategy initialized (device=%s)", self.device)

    # --- Flower hooks ---

    def configure_fit(
        self,
        server_round: int,
        parameters: Parameters,
        client_manager: ClientManager,
    ) -> List[Tuple[ClientProxy, FitIns]]:
        """Inject current_round into config so clients can log it."""
        config = {"current_round": server_round}
        fit_ins = FitIns(parameters, config)
        clients = client_manager.sample(
            num_clients=self.min_fit_clients,
            min_num_clients=self.min_available_clients,
        )
        return [(c, fit_ins) for c in clients]

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """Aggregate client weights and log fit metrics."""
        if failures:
            logger.warning("Round %d: %d client failures during fit.", server_round, len(failures))

        aggregated_params, metrics = super().aggregate_fit(server_round, results, failures)

        # Log per-client fit metrics
        client_metrics = []
        for _, fit_res in results:
            client_metrics.append({
                "num_examples": fit_res.num_examples,
                **{k: v for k, v in fit_res.metrics.items() if isinstance(v, (int, float, str))},
            })

        self.history["fit_metrics"].append({"round": server_round, "clients": client_metrics})
        logger.info("Round %d - FedAvg aggregation complete (%d clients)", server_round, len(results))

        return aggregated_params, metrics

    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, EvaluateRes]],
        failures: List[Union[Tuple[ClientProxy, EvaluateRes], BaseException]],
    ) -> Tuple[Optional[float], Dict[str, Scalar]]:
        """Aggregate client evaluation metrics and run global test evaluation."""
        loss_agg, metrics_agg = super().aggregate_evaluate(server_round, results, failures)

        # Log per-client eval metrics
        client_metrics = []
        for _, eval_res in results:
            client_metrics.append({
                "num_examples": eval_res.num_examples,
                **{k: v for k, v in eval_res.metrics.items() if isinstance(v, (int, float, str))},
            })
        self.history["eval_metrics"].append({"round": server_round, "clients": client_metrics})

        # Global test set evaluation (server-side, using aggregated global weights)
        if self.initial_parameters is not None or server_round > 0:
            self._evaluate_global_model(server_round)

        return loss_agg, metrics_agg

    def _evaluate_global_model(self, server_round: int) -> None:
        """Evaluate the current global model on the held-out test set."""
        # The global model weights are stored in self.initial_parameters after aggregation
        # We trigger this via the stored parameters from the last aggregate_fit
        try:
            metrics = evaluate_model(
                self._global_model,
                self.test_loader,
                self._criterion,
                self.device,
            )
            self.history["rounds"].append(server_round)
            self.history["global_loss"].append(metrics["loss"])
            self.history["global_accuracy"].append(metrics["accuracy"])
            self.history["global_auc_roc"].append(metrics["auc_roc"])

            logger.info(
                "  [GLOBAL TEST] Round %d: loss=%.4f | acc=%.4f | AUC=%.4f",
                server_round, metrics["loss"], metrics["accuracy"], metrics["auc_roc"],
            )
        except Exception as e:
            logger.warning("Global evaluation failed at round %d: %s", server_round, e)

    def update_global_model(self, parameters: NDArrays) -> None:
        """Update the server-side global model with aggregated parameters."""
        set_model_parameters(self._global_model, parameters)

    def save_metrics(self, path: Optional[str] = None) -> str:
        """Save full metrics history to JSON."""
        path = path or os.path.join(self.results_dir, "metrics.json")
        with open(path, "w") as f:
            json.dump(self.history, f, indent=2)
        logger.info("Metrics saved to %s", path)
        return path

    def get_global_model(self) -> ParticleClassifier:
        """Return the server-side global model."""
        return self._global_model

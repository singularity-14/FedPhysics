"""
fedphysics/model.py
===================
ParticleClassifier - a residual multi-layer perceptron for particle
physics event classification.

Architecture Design
-------------------
The architecture is inspired by the DNN baseline from the UCI HIGGS paper
(Baldi et al., 2014), with additions from modern best practices:

  Input (28 features)
      │
  ┌───▼───────────────┐
  │  Feature Embedding │   Linear(28 -> hidden[0]) + BN + ReLU + Dropout
  └───────────────────┘
      │
  ┌───▼───────────────┐
  │  Residual Block × N│   Each: BN + Linear + BN + ReLU + Dropout + Skip
  └───────────────────┘
      │
  ┌───▼───────────────┐
  │  Output Head       │   Linear(hidden[-1] -> 2) - raw logits
  └───────────────────┘

Residual connections allow gradients to flow cleanly even in deeper
configurations, and BatchNorm improves training stability across clients
with different signal/background ratios (non-IID data).
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Residual block
# ---------------------------------------------------------------------------

class ResidualBlock(nn.Module):
    """
    Fully-connected residual block with BatchNorm and Dropout.

    Structure:
        x -> BN -> Linear -> BN -> ReLU -> Dropout -> (+x if dims match)
    """

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.3):
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm1d(in_dim),
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
        )
        # Projection shortcut if dimensions change
        self.shortcut = (
            nn.Linear(in_dim, out_dim, bias=False) if in_dim != out_dim else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x) + self.shortcut(x)


# ---------------------------------------------------------------------------
# ParticleClassifier
# ---------------------------------------------------------------------------

class ParticleClassifier(nn.Module):
    """
    Residual MLP for particle physics event classification.

    Parameters
    ----------
    input_dim : int
        Number of input physics features (default: 28).
    hidden_dims : list of int
        Width of each hidden layer. Residual connections are applied
        between consecutive hidden layers.
    n_classes : int
        Number of output classes (2 for binary signal/background).
    dropout : float
        Dropout probability applied in each residual block.
    use_batch_norm : bool
        Whether to use BatchNorm in the embedding layer.

    Example
    -------
    >>> model = ParticleClassifier(input_dim=28, hidden_dims=[256, 128, 64, 32])
    >>> logits = model(torch.randn(32, 28))
    >>> logits.shape
    torch.Size([32, 2])
    """

    def __init__(
        self,
        input_dim: int = 28,
        hidden_dims: Optional[List[int]] = None,
        n_classes: int = 2,
        dropout: float = 0.3,
        use_batch_norm: bool = True,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 128, 64, 32]

        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.n_classes = n_classes

        # Input embedding
        embed_layers: List[nn.Module] = [nn.Linear(input_dim, hidden_dims[0])]
        if use_batch_norm:
            embed_layers.append(nn.BatchNorm1d(hidden_dims[0]))
        embed_layers.extend([nn.ReLU(inplace=True), nn.Dropout(p=dropout)])
        self.embed = nn.Sequential(*embed_layers)

        # Residual trunk
        self.trunk = nn.Sequential(*[
            ResidualBlock(in_d, out_d, dropout=dropout)
            for in_d, out_d in zip(hidden_dims[:-1], hidden_dims[1:])
        ])

        # Classification head
        self.head = nn.Linear(hidden_dims[-1], n_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        """Kaiming initialization for Linear layers."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embed(x)
        x = self.trunk(x)
        return self.head(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return class probabilities via softmax."""
        with torch.no_grad():
            return F.softmax(self.forward(x), dim=-1)

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Flower parameter utilities
# ---------------------------------------------------------------------------

def get_model_parameters(model: ParticleClassifier) -> List[np.ndarray]:
    """
    Extract model parameters as a list of NumPy arrays.
    Used by Flower to serialize model weights for aggregation.
    """
    return [val.cpu().numpy() for _, val in model.state_dict().items()]


def set_model_parameters(model: ParticleClassifier, parameters: List[np.ndarray]) -> None:
    """
    Set model parameters from a list of NumPy arrays.
    Used by Flower to deserialize aggregated weights onto each client's model.
    """
    state_dict = model.state_dict()
    params_dict = zip(state_dict.keys(), parameters)
    new_state_dict = {k: torch.tensor(v, dtype=state_dict[k].dtype) for k, v in params_dict}
    model.load_state_dict(new_state_dict, strict=True)


def build_model(cfg: dict) -> ParticleClassifier:
    """Construct a ParticleClassifier from a config dict."""
    return ParticleClassifier(
        input_dim=cfg.get("input_dim", 28),
        hidden_dims=cfg.get("hidden_dims", [256, 128, 64, 32]),
        dropout=cfg.get("dropout", 0.3),
        use_batch_norm=cfg.get("use_batch_norm", True),
    )

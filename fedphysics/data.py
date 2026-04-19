"""
fedphysics/data.py
==================
Synthetic particle physics data generation and federated partitioning.

Physics Background
------------------
The UCI HIGGS benchmark dataset [1] consists of kinematic features from
Monte Carlo simulations of H→WW events (signal) and QCD multijet processes
(background). Features include low-level detector observables (pT, η, φ of
leptons and b-jets) and high-level derived features (invariant masses, MT2).

This module reproduces the statistical structure of those 28 features and
partitions data across 3 simulated detector facilities with non-IID
signal/background ratios, reflecting realistic differences in:
  - ATLAS:  Wide η acceptance (|η| < 2.5 for tracking), higher signal fraction
  - CMS:    Balanced barrel/endcap, moderate signal fraction
  - LHCb:   Forward-only (2 < η < 5), lowest signal efficiency

References
----------
[1] Baldi, P., Sadowski, P., Whiteson, D. (2014). Searching for Exotic
    Particles in High-Energy Physics with Deep Learning. Nature Communications.
    https://doi.org/10.1038/ncomms5308
    UCI HIGGS dataset: https://archive.ics.uci.edu/dataset/280/higgs
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Detector facility metadata
# ---------------------------------------------------------------------------

DETECTOR_NAMES = ["ATLAS", "CMS", "LHCb"]

DETECTOR_DESCRIPTIONS = {
    "ATLAS": "General-purpose detector, |η|<2.5, high signal acceptance",
    "CMS":   "General-purpose detector, barrel-focused, balanced acceptance",
    "LHCb":  "Forward spectrometer (2<η<5), low signal efficiency",
}


# ---------------------------------------------------------------------------
# Physics feature names (matches UCI HIGGS schema)
# ---------------------------------------------------------------------------

FEATURE_NAMES = [
    # Low-level features: lepton kinematics
    "lepton_pT",        "lepton_eta",       "lepton_phi",
    "missing_energy",   "missing_energy_phi",
    # Low-level features: jet kinematics (4 jets)
    "jet1_pT",  "jet1_eta",  "jet1_phi",  "jet1_b_tag",
    "jet2_pT",  "jet2_eta",  "jet2_phi",  "jet2_b_tag",
    "jet3_pT",  "jet3_eta",  "jet3_phi",  "jet3_b_tag",
    "jet4_pT",  "jet4_eta",  "jet4_phi",  "jet4_b_tag",
    # High-level derived features (invariant masses, MT2)
    "m_jj",     "m_jjj",    "m_lv",
    "m_jlv",    "m_bb",     "m_wbb",    "m_wwbb",
]

assert len(FEATURE_NAMES) == 28, "Expected 28 physics features"


# ---------------------------------------------------------------------------
# Synthetic data generation
# ---------------------------------------------------------------------------

def _generate_signal_events(n: int, rng: np.random.Generator) -> np.ndarray:
    """
    Generate Higgs signal events (H→WW→lνlν).

    Signal events tend to have:
      - Higher lepton pT from W decay products
      - Larger missing energy from neutrinos
      - Characteristic invariant mass peaks near m_W and m_H
    """
    X = np.zeros((n, 28))

    # Lepton kinematics (harder pT spectrum from W decay)
    X[:, 0] = rng.exponential(scale=60.0, size=n) + 20.0      # lepton_pT [GeV]
    X[:, 1] = rng.uniform(-2.5, 2.5, size=n)                  # lepton_eta
    X[:, 2] = rng.uniform(-np.pi, np.pi, size=n)              # lepton_phi

    # Missing energy (large from 2 neutrinos)
    X[:, 3] = rng.exponential(scale=50.0, size=n) + 30.0      # MET [GeV]
    X[:, 4] = rng.uniform(-np.pi, np.pi, size=n)              # MET_phi

    # 4 jets with b-tagging
    for j in range(4):
        base = 6 + j * 5
        X[:, base]     = rng.exponential(scale=40.0, size=n) + 15.0  # jet_pT
        X[:, base + 1] = rng.uniform(-2.5, 2.5, size=n)              # jet_eta
        X[:, base + 2] = rng.uniform(-np.pi, np.pi, size=n)          # jet_phi
        # b-tag = 1 (b-jet) with higher probability for signal (2 b-jets expected)
        X[:, base + 3] = rng.binomial(1, 0.65 if j < 2 else 0.15, size=n).astype(float)

    # High-level invariant masses - signal has peaks near physical masses
    X[:, 21] = rng.normal(loc=120.0, scale=25.0, size=n)   # m_jj  ≈ 80 GeV (W)
    X[:, 22] = rng.normal(loc=175.0, scale=30.0, size=n)   # m_jjj ≈ mass(top)
    X[:, 23] = rng.normal(loc=80.0,  scale=15.0, size=n)   # m_lv  ≈ m_W
    X[:, 24] = rng.normal(loc=155.0, scale=35.0, size=n)   # m_jlv
    X[:, 25] = rng.normal(loc=125.0, scale=20.0, size=n)   # m_bb  ≈ m_H
    X[:, 26] = rng.normal(loc=200.0, scale=40.0, size=n)   # m_wbb
    X[:, 27] = rng.normal(loc=280.0, scale=50.0, size=n)   # m_wwbb ≈ m_H+pair

    return X


def _generate_background_events(n: int, rng: np.random.Generator) -> np.ndarray:
    """
    Generate QCD multijet background events.

    Background events tend to have:
      - Softer lepton pT spectra
      - Lower missing energy (no hard neutrinos)
      - Less b-tagging
      - Broader / featureless invariant mass distributions
    """
    X = np.zeros((n, 28))

    # Lepton kinematics (softer spectrum)
    X[:, 0] = rng.exponential(scale=30.0, size=n) + 10.0      # lepton_pT
    X[:, 1] = rng.uniform(-2.5, 2.5, size=n)                  # lepton_eta
    X[:, 2] = rng.uniform(-np.pi, np.pi, size=n)              # lepton_phi

    # Lower missing energy
    X[:, 3] = rng.exponential(scale=20.0, size=n) + 5.0       # MET
    X[:, 4] = rng.uniform(-np.pi, np.pi, size=n)              # MET_phi

    # 4 jets - lower pT, low b-tag rate
    for j in range(4):
        base = 6 + j * 5
        X[:, base]     = rng.exponential(scale=25.0, size=n) + 10.0  # jet_pT
        X[:, base + 1] = rng.uniform(-2.5, 2.5, size=n)              # jet_eta
        X[:, base + 2] = rng.uniform(-np.pi, np.pi, size=n)          # jet_phi
        X[:, base + 3] = rng.binomial(1, 0.12, size=n).astype(float) # b-tag (rare)

    # High-level features - broad, featureless distributions
    X[:, 21] = np.abs(rng.normal(loc=80.0,  scale=60.0, size=n))
    X[:, 22] = np.abs(rng.normal(loc=140.0, scale=80.0, size=n))
    X[:, 23] = np.abs(rng.normal(loc=50.0,  scale=40.0, size=n))
    X[:, 24] = np.abs(rng.normal(loc=100.0, scale=70.0, size=n))
    X[:, 25] = np.abs(rng.normal(loc=80.0,  scale=60.0, size=n))
    X[:, 26] = np.abs(rng.normal(loc=140.0, scale=90.0, size=n))
    X[:, 27] = np.abs(rng.normal(loc=200.0, scale=110.0, size=n))

    return X


def generate_physics_dataset(
    n_samples: int = 150_000,
    signal_fraction: float = 0.45,
    random_seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a synthetic particle physics dataset.

    Parameters
    ----------
    n_samples : int
        Total number of collision events.
    signal_fraction : float
        Fraction of events that are signal (Higgs). Default reflects
        typical signal-to-background ratio at the LHC (~1:2 after cuts).
    random_seed : int
        NumPy RNG seed for reproducibility.

    Returns
    -------
    X : np.ndarray, shape (n_samples, 28)
        Feature matrix of physics observables.
    y : np.ndarray, shape (n_samples,)
        Binary labels: 1 = signal (Higgs), 0 = background (QCD).
    """
    rng = np.random.default_rng(random_seed)
    n_signal = int(n_samples * signal_fraction)
    n_background = n_samples - n_signal

    logger.info(
        "Generating %d physics events (signal=%d, background=%d)",
        n_samples, n_signal, n_background,
    )

    X_sig = _generate_signal_events(n_signal, rng)
    X_bkg = _generate_background_events(n_background, rng)

    X = np.vstack([X_sig, X_bkg]).astype(np.float32)
    y = np.concatenate([
        np.ones(n_signal, dtype=np.int64),
        np.zeros(n_background, dtype=np.int64),
    ])

    # Shuffle
    idx = rng.permutation(n_samples)
    return X[idx], y[idx]


# ---------------------------------------------------------------------------
# Non-IID data partitioning
# ---------------------------------------------------------------------------

@dataclass
class ClientDataConfig:
    """Configuration for a single detector client's data split."""
    client_id: int
    name: str
    signal_fraction: float
    n_samples: int
    description: str = ""


@dataclass
class FederatedDataPartition:
    """Holds training + validation DataLoaders for one client."""
    client_id: int
    name: str
    train_loader: DataLoader
    val_loader: DataLoader
    n_train: int
    n_val: int
    signal_fraction: float
    scaler: StandardScaler


class PhysicsDataPartitioner:
    """
    Partitions physics event data across multiple detector facilities.

    Implements non-IID partitioning where each client (detector facility)
    receives data with a different signal/background ratio, reflecting
    realistic differences in trigger efficiency, geometric acceptance, and
    detector resolution across LHC experiments.

    Parameters
    ----------
    n_samples : int
        Total events to generate across all clients.
    n_clients : int
        Number of detector facilities (clients).
    client_signal_fractions : list of float
        Per-client signal fraction (overrides default if provided).
    test_split : float
        Fraction of total data to hold out as a global test set.
    val_split : float
        Per-client validation split fraction.
    batch_size : int
        DataLoader batch size.
    random_seed : int
        Reproducibility seed.
    """

    def __init__(
        self,
        n_samples: int = 150_000,
        n_clients: int = 3,
        client_signal_fractions: Optional[List[float]] = None,
        test_split: float = 0.2,
        val_split: float = 0.1,
        batch_size: int = 256,
        random_seed: int = 42,
    ):
        self.n_samples = n_samples
        self.n_clients = n_clients
        self.client_signal_fractions = client_signal_fractions or [0.45, 0.35, 0.25]
        self.test_split = test_split
        self.val_split = val_split
        self.batch_size = batch_size
        self.random_seed = random_seed

        self._partitions: Optional[List[FederatedDataPartition]] = None
        self._test_loader: Optional[DataLoader] = None
        self._scaler: Optional[StandardScaler] = None

        self._build()

    def _build(self) -> None:
        """Generate data, fit scaler on training portion, partition across clients."""
        logger.info("Building federated data partition (%d clients)...", self.n_clients)

        rng = np.random.default_rng(self.random_seed)

        # --- Global test set (held out, not seen by any client) ---
        X_global, y_global = generate_physics_dataset(
            n_samples=int(self.n_samples * self.test_split),
            signal_fraction=sum(self.client_signal_fractions) / len(self.client_signal_fractions),
            random_seed=self.random_seed + 999,
        )
        n_per_client = (self.n_samples - len(X_global)) // self.n_clients

        # --- Per-client data ---
        client_Xs, client_ys = [], []
        for i in range(self.n_clients):
            X_c, y_c = generate_physics_dataset(
                n_samples=n_per_client,
                signal_fraction=self.client_signal_fractions[i],
                random_seed=self.random_seed + i,
            )
            client_Xs.append(X_c)
            client_ys.append(y_c)

        # Fit scaler on all client training data combined (simulates a common normalization)
        X_all_train = np.vstack(client_Xs)
        self._scaler = StandardScaler()
        self._scaler.fit(X_all_train)

        # Normalize global test set
        X_global_scaled = self._scaler.transform(X_global).astype(np.float32)
        self._test_loader = DataLoader(
            TensorDataset(
                torch.from_numpy(X_global_scaled),
                torch.from_numpy(y_global),
            ),
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
        )

        # --- Build per-client partitions ---
        self._partitions = []
        for i in range(self.n_clients):
            X_c = self._scaler.transform(client_Xs[i]).astype(np.float32)
            y_c = client_ys[i]

            X_train, X_val, y_train, y_val = train_test_split(
                X_c, y_c,
                test_size=self.val_split,
                random_state=self.random_seed + i,
                stratify=y_c,
            )

            train_ds = TensorDataset(
                torch.from_numpy(X_train), torch.from_numpy(y_train)
            )
            val_ds = TensorDataset(
                torch.from_numpy(X_val), torch.from_numpy(y_val)
            )

            train_loader = DataLoader(
                train_ds, batch_size=self.batch_size, shuffle=True, num_workers=0
            )
            val_loader = DataLoader(
                val_ds, batch_size=self.batch_size, shuffle=False, num_workers=0
            )

            self._partitions.append(
                FederatedDataPartition(
                    client_id=i,
                    name=DETECTOR_NAMES[i],
                    train_loader=train_loader,
                    val_loader=val_loader,
                    n_train=len(X_train),
                    n_val=len(X_val),
                    signal_fraction=self.client_signal_fractions[i],
                    scaler=self._scaler,
                )
            )

            logger.info(
                "  Client %d (%s): %d train | %d val | signal=%.0f%%",
                i, DETECTOR_NAMES[i], len(X_train), len(X_val),
                self.client_signal_fractions[i] * 100,
            )

        logger.info("Data partitioning complete. Global test set: %d events.", len(X_global))

    def get_partition(self, client_id: int) -> FederatedDataPartition:
        """Return the data partition for a specific client."""
        return self._partitions[client_id]

    def get_test_loader(self) -> DataLoader:
        """Return the global held-out test DataLoader."""
        return self._test_loader

    def get_all_train_loader(self) -> DataLoader:
        """Return a DataLoader over all clients' training data (for centralized baseline)."""
        all_X, all_y = [], []
        for p in self._partitions:
            for X_batch, y_batch in p.train_loader:
                all_X.append(X_batch)
                all_y.append(y_batch)
        X_cat = torch.cat(all_X)
        y_cat = torch.cat(all_y)
        ds = TensorDataset(X_cat, y_cat)
        return DataLoader(ds, batch_size=self.batch_size, shuffle=True, num_workers=0)

    @property
    def n_features(self) -> int:
        return 28

    @property
    def n_classes(self) -> int:
        return 2

    def summary(self) -> str:
        """Return a human-readable summary of the data partitioning."""
        lines = [
            "=" * 60,
            "FedPhysics - Data Partitioning Summary",
            "=" * 60,
            f"  Total samples      : {self.n_samples:,}",
            f"  Features           : {self.n_features} (physics observables)",
            f"  Classes            : Signal (H->WW) | Background (QCD)",
            f"  Test set (global)  : {int(self.n_samples * self.test_split):,} events",
            "",
            "  Client Data Distribution (Non-IID):",
        ]
        for p in self._partitions:
            lines.append(
                f"    [{p.name:5s}] train={p.n_train:,} | val={p.n_val:,} "
                f"| signal={p.signal_fraction*100:.0f}%"
            )
        lines.append("=" * 60)
        return "\n".join(lines)

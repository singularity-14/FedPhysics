"""
fedphysics/data.py
==================
Real particle physics data loading and federated partitioning.

Physics Background
------------------
The dataset used is the UCI HIGGS benchmark dataset [1], which consists of kinematic features from
Monte Carlo simulations of H->WW events (signal) and QCD multijet processes (background).

This module downloads the real dataset and partitions it across 3 simulated detector facilities
with non-IID signal/background ratios, reflecting realistic differences in:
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
# Real dataset loading
# ---------------------------------------------------------------------------

import os
import urllib.request
import pandas as pd

def download_higgs_data(data_dir: str = "data") -> str:
    """Download the UCI HIGGS dataset if it doesn't exist locally."""
    os.makedirs(data_dir, exist_ok=True)
    filepath = os.path.join(data_dir, "HIGGS.csv.gz")
    if not os.path.exists(filepath):
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00280/HIGGS.csv.gz"
        logger.info("Downloading HIGGS dataset from %s (2.6GB, might take several minutes)...", url)
        urllib.request.urlretrieve(url, filepath)
        logger.info("Download complete.")
    return filepath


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

        filepath = download_higgs_data()

        # We need a pool of data to draw our subsets from.
        # Ensure we read enough data to satisfy all the fraction and subset requirements.
        # Loading 4x the total samples should give plenty of signal/background combinations.
        rows_to_read = self.n_samples * 4
        logger.info("Loading %d rows from %s to build partitions...", rows_to_read, filepath)
        
        # Read a chunk of the dataset to memory
        df = pd.read_csv(filepath, header=None, nrows=rows_to_read)
        
        # Column 0 is the label, 1-28 are features
        y_all = df.iloc[:, 0].values.astype(np.int64)
        X_all = df.iloc[:, 1:].values.astype(np.float32)

        rng = np.random.default_rng(self.random_seed)
        
        # Split into signal and background pools
        idx_sig = np.where(y_all == 1)[0]
        idx_bkg = np.where(y_all == 0)[0]
        rng.shuffle(idx_sig)
        rng.shuffle(idx_bkg)

        X_sig, y_sig = X_all[idx_sig], y_all[idx_sig]
        X_bkg, y_bkg = X_all[idx_bkg], y_all[idx_bkg]

        ptr_sig, ptr_bkg = 0, 0

        def get_subset(n: int, sf: float) -> Tuple[np.ndarray, np.ndarray]:
            """Helper to extract an exactly sized and proportioned disjoint subset."""
            nonlocal ptr_sig, ptr_bkg
            n_sig = int(n * sf)
            n_bkg = n - n_sig
            if ptr_sig + n_sig > len(X_sig) or ptr_bkg + n_bkg > len(X_bkg):
                raise ValueError(
                    f"Not enough data loaded to satisfy split (need {n_sig} sig, {n_bkg} bkg. "
                    f"Have {len(X_sig)-ptr_sig} sig, {len(X_bkg)-ptr_bkg} bkg left). Increase nrows."
                )
            
            X_s = X_sig[ptr_sig : ptr_sig + n_sig]
            y_s = y_sig[ptr_sig : ptr_sig + n_sig]
            X_b = X_bkg[ptr_bkg : ptr_bkg + n_bkg]
            y_b = y_bkg[ptr_bkg : ptr_bkg + n_bkg]
            
            ptr_sig += n_sig
            ptr_bkg += n_bkg
            
            X_cmb = np.vstack([X_s, X_b])
            y_cmb = np.concatenate([y_s, y_b])
            
            # Shuffle the combined subset
            idx = rng.permutation(n)
            return X_cmb[idx], y_cmb[idx]

        # --- Global test set (held out, not seen by any client) ---
        test_n = int(self.n_samples * self.test_split)
        test_sf = sum(self.client_signal_fractions) / len(self.client_signal_fractions)
        X_global, y_global = get_subset(test_n, test_sf)

        n_per_client = (self.n_samples - len(X_global)) // self.n_clients

        # --- Per-client data ---
        client_Xs, client_ys = [], []
        for i in range(self.n_clients):
            X_c, y_c = get_subset(n_per_client, self.client_signal_fractions[i])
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

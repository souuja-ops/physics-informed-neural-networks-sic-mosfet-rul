"""
preprocessing.py
----------------
Normalisation, sequence construction, and train/val/test splitting
for SiC MOSFET degradation data.

Produces tensors of shape:
    X : (batch, seq_len - 1, n_features)   ← input window
    y : (batch, seq_len - 1, n_features)   ← next-step targets
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from typing import Tuple, List, Dict
import joblib
from pathlib import Path

FEATURES = ["RDS_on", "Ig", "Vth"]
N_FEATURES = len(FEATURES)

# Split ratios
TRAIN_FRAC = 0.70
VAL_FRAC   = 0.15
# TEST_FRAC  = 0.15  (remainder)


# ---------------------------------------------------------------------------
# Dataset class
# ---------------------------------------------------------------------------

class DegradationDataset(Dataset):
    """
    PyTorch Dataset wrapping (X, y, temperatures) tensors.

    X            : (N, T-1, F)  input sequences
    y            : (N, T-1, F)  target sequences (next-step values)
    temperatures : (N,)         per-device temperature (for physics loss)
    """

    def __init__(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        temperatures: torch.Tensor,
    ):
        assert X.shape[0] == y.shape[0] == temperatures.shape[0]
        self.X = X
        self.y = y
        self.temperatures = temperatures

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx], self.temperatures[idx]


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

class FeatureScaler:
    """Wraps per-feature MinMaxScaler; handles 3-D tensors."""

    def __init__(self):
        self.scalers: Dict[str, MinMaxScaler] = {f: MinMaxScaler() for f in FEATURES}
        self.is_fit = False

    def fit(self, sequences: List[dict]) -> None:
        """Fit each scaler on all values across all sequences."""
        all_values = {f: [] for f in FEATURES}
        for seq in sequences:
            for f in FEATURES:
                all_values[f].extend(seq[f].tolist())
        for f in FEATURES:
            vals = np.array(all_values[f]).reshape(-1, 1)
            self.scalers[f].fit(vals)
        self.is_fit = True

    def transform_sequence(self, seq: dict) -> np.ndarray:
        """
        Transform one sequence dict → normalised array (T, F).
        """
        cols = []
        for f in FEATURES:
            vals = seq[f].reshape(-1, 1)
            scaled = self.scalers[f].transform(vals)
            cols.append(scaled)
        return np.hstack(cols)  # shape (T, F)

    def inverse_transform(self, arr: np.ndarray) -> np.ndarray:
        """
        arr : (N, F) or (N, T, F)
        """
        original_shape = arr.shape
        if arr.ndim == 3:
            N, T, F = arr.shape
            arr = arr.reshape(-1, F)
        out = np.zeros_like(arr)
        for i, f in enumerate(FEATURES):
            out[:, i] = self.scalers[f].inverse_transform(
                arr[:, i].reshape(-1, 1)
            ).ravel()
        if len(original_shape) == 3:
            out = out.reshape(original_shape)
        return out

    def save(self, path: str = "models/scaler.pkl") -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        print(f"[Scaler] Saved to {path}")

    @staticmethod
    def load(path: str = "models/scaler.pkl") -> "FeatureScaler":
        scaler = joblib.load(path)
        return scaler


# ---------------------------------------------------------------------------
# Main preprocessing pipeline
# ---------------------------------------------------------------------------

def preprocess(
    sequences: List[dict],
    batch_size: int = 32,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader, FeatureScaler]:
    """
    Full preprocessing pipeline.

    Parameters
    ----------
    sequences  : list of dicts from data_generator
    batch_size : int
    seed       : int  for reproducible shuffling

    Returns
    -------
    train_loader, val_loader, test_loader, scaler
    """
    rng = np.random.default_rng(seed)

    n = len(sequences)
    indices = np.arange(n)
    rng.shuffle(indices)

    n_train = int(n * TRAIN_FRAC)
    n_val   = int(n * VAL_FRAC)

    train_idx = indices[:n_train]
    val_idx   = indices[n_train : n_train + n_val]
    test_idx  = indices[n_train + n_val :]

    # Fit scaler on training sequences only
    train_seqs = [sequences[i] for i in train_idx]
    scaler = FeatureScaler()
    scaler.fit(train_seqs)

    def build_tensors(idx_list: np.ndarray):
        X_list, y_list, T_list = [], [], []
        for i in idx_list:
            seq = sequences[i]
            normalised = scaler.transform_sequence(seq)  # (T, F)
            X_list.append(normalised[:-1])   # input:  t=0..T-2
            y_list.append(normalised[1:])    # target: t=1..T-1
            T_list.append(seq["temperature"])
        X  = torch.tensor(np.array(X_list), dtype=torch.float32)
        y  = torch.tensor(np.array(y_list), dtype=torch.float32)
        Tv = torch.tensor(np.array(T_list), dtype=torch.float32)
        return X, y, Tv

    X_tr, y_tr, T_tr = build_tensors(train_idx)
    X_va, y_va, T_va = build_tensors(val_idx)
    X_te, y_te, T_te = build_tensors(test_idx)

    print(
        f"[Preprocessing] Split → train={len(X_tr)}, "
        f"val={len(X_va)}, test={len(X_te)} | "
        f"sequence shape: {X_tr.shape}"
    )

    def make_loader(X, y, T, shuffle: bool) -> DataLoader:
        ds = DegradationDataset(X, y, T)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=False)

    train_loader = make_loader(X_tr, y_tr, T_tr, shuffle=True)
    val_loader   = make_loader(X_va, y_va, T_va, shuffle=False)
    test_loader  = make_loader(X_te, y_te, T_te, shuffle=False)

    return train_loader, val_loader, test_loader, scaler

"""
evaluation.py
-------------
Model evaluation utilities for SiC MOSFET degradation prediction.

Metrics: RMSE, MAE, R², MAPE
Outputs: prediction arrays, per-condition breakdowns
"""

import numpy as np
import torch
from torch.utils.data import DataLoader
from typing import Tuple, Dict

from lstm_model import LSTMDegradationModel
from pinn_model import PINNDegradationModel


def physics_violation_rate(predictions: np.ndarray) -> float:
    """
    Fraction of time steps where prediction decreases (monotonicity violation).

    predictions : np.ndarray  shape (N, T, F)
    Returns     : float in [0, 1]
    """
    diff = np.diff(predictions, axis=1)
    return float((diff < 0).astype(float).mean())

DEVICE = torch.device("cpu")


# ---------------------------------------------------------------------------
# Core metric functions
# ---------------------------------------------------------------------------

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot < 1e-12:
        return 1.0
    return float(1.0 - ss_res / ss_tot)


def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    """Mean Absolute Percentage Error (%)."""
    return float(100.0 * np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + eps))))


def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "RMSE": rmse(y_true, y_pred),
        "MAE":  mae(y_true, y_pred),
        "R2":   r_squared(y_true, y_pred),
        "MAPE": mape(y_true, y_pred),
    }


# ---------------------------------------------------------------------------
# Prediction extraction
# ---------------------------------------------------------------------------

def get_predictions(
    model: torch.nn.Module,
    loader: DataLoader,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run model on a DataLoader, collect predictions and targets.

    Returns
    -------
    preds  : np.ndarray  (N, T, F)
    trues  : np.ndarray  (N, T, F)
    temps  : np.ndarray  (N,)
    """
    model.eval()
    all_preds, all_trues, all_temps = [], [], []

    with torch.no_grad():
        for X, y, temps in loader:
            X = X.to(DEVICE)
            out, _ = model(X)
            all_preds.append(out.cpu().numpy())
            all_trues.append(y.numpy())
            all_temps.append(temps.numpy())

    preds = np.concatenate(all_preds, axis=0)   # (N, T, F)
    trues = np.concatenate(all_trues, axis=0)
    temps = np.concatenate(all_temps, axis=0)    # (N,)
    return preds, trues, temps


# ---------------------------------------------------------------------------
# Full evaluation
# ---------------------------------------------------------------------------

def evaluate_model(
    model:  torch.nn.Module,
    loader: DataLoader,
    name:   str = "Model",
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate model on loader, print and return metrics.

    Returns
    -------
    metrics : dict
    preds   : (N, T, F)
    trues   : (N, T, F)
    temps   : (N,)
    """
    preds, trues, temps = get_predictions(model, loader)

    # Flatten to (N*T, F) for global metrics
    N, T, F = preds.shape
    p_flat = preds.reshape(-1, F)
    t_flat = trues.reshape(-1, F)

    feature_names = ["RDS_on", "Ig", "Vth"]
    all_metrics = {}

    print(f"\n{'='*55}")
    print(f"  Evaluation: {name}")
    print(f"{'='*55}")
    print(f"  {'Metric':<12} {'All':>10} ", end="")
    for fn in feature_names:
        print(f"  {fn:>10}", end="")
    print()
    print(f"  {'-'*55}")

    for metric_name, fn in [("RMSE", rmse), ("MAE", mae), ("R2", r_squared), ("MAPE", mape)]:
        overall = fn(t_flat, p_flat)
        per_feat = [fn(t_flat[:, i], p_flat[:, i]) for i in range(F)]
        all_metrics[metric_name] = overall
        for i, fn_name in enumerate(feature_names):
            all_metrics[f"{metric_name}_{fn_name}"] = per_feat[i]

        print(f"  {metric_name:<12} {overall:>10.4f}", end="")
        for v in per_feat:
            print(f"  {v:>10.4f}", end="")
        print()

    print(f"{'='*55}\n")
    return all_metrics, preds, trues, temps


# ---------------------------------------------------------------------------
# Condition-based breakdown (temperature bins)
# ---------------------------------------------------------------------------

def evaluate_by_condition(
    preds: np.ndarray,
    trues: np.ndarray,
    temps: np.ndarray,
    n_bins: int = 3,
) -> Dict:
    """
    Break down RMSE by temperature bins.

    Returns
    -------
    dict: {bin_label: {"temp_range": (lo, hi), "RMSE": float, "R2": float}}
    """
    temp_bins = np.percentile(temps, np.linspace(0, 100, n_bins + 1))
    results = {}

    N, T, F = preds.shape

    for b in range(n_bins):
        lo, hi = temp_bins[b], temp_bins[b + 1]
        if b == n_bins - 1:
            mask = (temps >= lo) & (temps <= hi)
        else:
            mask = (temps >= lo) & (temps < hi)

        if mask.sum() == 0:
            continue

        p_sub = preds[mask].reshape(-1, F)
        t_sub = trues[mask].reshape(-1, F)

        label = f"T={lo:.0f}-{hi:.0f}°C"
        results[label] = {
            "temp_range": (lo, hi),
            "n_devices":  int(mask.sum()),
            "RMSE":       rmse(t_sub, p_sub),
            "R2":         r_squared(t_sub, p_sub),
            "MAE":        mae(t_sub, p_sub),
        }

    return results


# ---------------------------------------------------------------------------
# Frequency-based breakdown
# ---------------------------------------------------------------------------

def evaluate_by_frequency(
    preds:  np.ndarray,
    trues:  np.ndarray,
    freqs:  np.ndarray,
    n_bins: int = 3,
) -> Dict:
    """
    Break down RMSE by switching frequency bins.
    """
    freq_bins = np.percentile(freqs, np.linspace(0, 100, n_bins + 1))
    results = {}
    N, T, F = preds.shape

    for b in range(n_bins):
        lo, hi = freq_bins[b], freq_bins[b + 1]
        if b == n_bins - 1:
            mask = (freqs >= lo) & (freqs <= hi)
        else:
            mask = (freqs >= lo) & (freqs < hi)

        if mask.sum() == 0:
            continue

        p_sub = preds[mask].reshape(-1, F)
        t_sub = trues[mask].reshape(-1, F)

        label = f"f={lo/1e3:.0f}-{hi/1e3:.0f}kHz"
        results[label] = {
            "freq_range": (lo, hi),
            "n_devices":  int(mask.sum()),
            "RMSE":       rmse(t_sub, p_sub),
            "R2":         r_squared(t_sub, p_sub),
            "MAE":        mae(t_sub, p_sub),
        }

    return results

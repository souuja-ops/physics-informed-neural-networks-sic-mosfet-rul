"""
utils/
------
Shared utility functions for the SiC PINN project.
"""

import numpy as np
import torch
import random
from pathlib import Path


def set_global_seed(seed: int = 42) -> None:
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dirs(*dirs: str) -> None:
    """Create directories if they do not exist."""
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


def count_parameters(model: torch.nn.Module) -> int:
    """Count trainable parameters in a PyTorch model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def format_number(n: float, precision: int = 4) -> str:
    """Format a float with given precision, using scientific notation for small values."""
    if abs(n) < 1e-3 and n != 0:
        return f"{n:.{precision}e}"
    return f"{n:.{precision}f}"


def moving_average(values: list, window: int = 5) -> np.ndarray:
    """Compute centred moving average for smoothing loss curves."""
    arr = np.array(values, dtype=float)
    if len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    smoothed = np.convolve(arr, kernel, mode="same")
    return smoothed


def physics_violation_rate(predictions: np.ndarray) -> float:
    """
    Compute the fraction of time steps where the prediction decreases
    (monotonicity violation), averaged over batch and features.

    predictions : np.ndarray  shape (N, T, F)
    Returns     : float  violation rate in [0, 1]
    """
    diff = np.diff(predictions, axis=1)          # (N, T-1, F)
    violations = (diff < 0).astype(float)
    return float(violations.mean())


def rul_from_degradation(
    degradation: np.ndarray,
    failure_threshold: float = 0.85,
    cycle_max: float = 1000.0,
) -> np.ndarray:
    """
    Estimate Remaining Useful Life from a normalised degradation index.

    degradation       : np.ndarray  shape (...), values in [0, 1]
    failure_threshold : float       degradation level at end-of-life
    cycle_max         : float       total design cycle life

    Returns
    -------
    np.ndarray  RUL in cycles (same shape as input)
    """
    remaining_fraction = np.clip(failure_threshold - degradation, 0.0, 1.0) / failure_threshold
    return remaining_fraction * cycle_max

"""
train.py
--------
Training pipelines for both LSTM (baseline) and PINN models.

Features:
- Configurable hyperparameters
- Best-model checkpointing
- Early stopping
- Detailed per-epoch logging
- Returns training history for plotting
"""

import time
from pathlib import Path
from typing import Tuple, Dict, List

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from lstm_model import LSTMDegradationModel, LSTMLoss
from pinn_model import PINNDegradationModel, PINNLoss

DEVICE = torch.device("cpu")
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Training configuration dataclass (plain dict for simplicity)
# ---------------------------------------------------------------------------

DEFAULT_LSTM_CFG: Dict = {
    "lr":              1e-3,
    "epochs":          60,
    "patience":        10,
    "input_size":      3,
    "hidden_size":     128,
    "num_layers":      2,
    "output_size":     3,
    "dropout":         0.1,
}

DEFAULT_PINN_CFG: Dict = {
    "lr":              1e-3,
    "epochs":          60,
    "patience":        10,
    "input_size":      3,
    "hidden_size":     128,
    "num_layers":      2,
    "output_size":     3,
    "dropout":         0.1,
    "lambda_physics":  0.5,
    "w_mono":          1.0,
    "w_neg":           1.0,
    "w_jump":          0.5,
    "w_arr":           0.5,
}


# ---------------------------------------------------------------------------
# Helper: one epoch
# ---------------------------------------------------------------------------

def _run_epoch_lstm(
    model:       LSTMDegradationModel,
    loader:      DataLoader,
    criterion:   LSTMLoss,
    optimizer:   torch.optim.Optimizer,
    training:    bool,
) -> float:
    model.train(training)
    total_loss = 0.0
    n_batches  = 0

    with torch.set_grad_enabled(training):
        for X, y, _ in loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            out, _ = model(X)
            loss = criterion(out, y)

            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item()
            n_batches  += 1

    return total_loss / max(n_batches, 1)


def _run_epoch_pinn(
    model:       PINNDegradationModel,
    loader:      DataLoader,
    criterion:   PINNLoss,
    optimizer:   torch.optim.Optimizer,
    training:    bool,
) -> Tuple[float, float, float]:
    model.train(training)
    total_loss = 0.0
    data_loss  = 0.0
    phys_loss  = 0.0
    n_batches  = 0

    with torch.set_grad_enabled(training):
        for X, y, temps in loader:
            X, y, temps = X.to(DEVICE), y.to(DEVICE), temps.to(DEVICE)
            out, _ = model(X)
            l_total, l_data, l_phys, _ = criterion(out, y, temps)

            if training:
                optimizer.zero_grad()
                l_total.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += l_total.item()
            data_loss  += l_data.item()
            phys_loss  += l_phys.item()
            n_batches  += 1

    nb = max(n_batches, 1)
    return total_loss / nb, data_loss / nb, phys_loss / nb


# ---------------------------------------------------------------------------
# LSTM training
# ---------------------------------------------------------------------------

def train_lstm(
    train_loader: DataLoader,
    val_loader:   DataLoader,
    cfg:          Dict = None,
    verbose:      bool = True,
) -> Tuple[LSTMDegradationModel, Dict[str, List[float]]]:
    """
    Train the LSTM baseline model.

    Returns
    -------
    model   : best-checkpoint LSTMDegradationModel
    history : dict with 'train_loss', 'val_loss' lists
    """
    if cfg is None:
        cfg = DEFAULT_LSTM_CFG

    torch.manual_seed(42)

    model = LSTMDegradationModel(
        input_size=cfg["input_size"],
        hidden_size=cfg["hidden_size"],
        num_layers=cfg["num_layers"],
        output_size=cfg["output_size"],
        dropout=cfg["dropout"],
    ).to(DEVICE)

    criterion = LSTMLoss()
    optimizer = Adam(model.parameters(), lr=cfg["lr"])
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    patience_counter = 0
    best_ckpt = MODELS_DIR / "lstm_best.pt"
    t0 = time.time()

    for epoch in range(1, cfg["epochs"] + 1):
        tr_loss  = _run_epoch_lstm(model, train_loader, criterion, optimizer, training=True)
        val_loss = _run_epoch_lstm(model, val_loader,   criterion, optimizer, training=False)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_ckpt)
            patience_counter = 0
        else:
            patience_counter += 1

        if verbose and (epoch % 10 == 0 or epoch == 1):
            elapsed = time.time() - t0
            print(
                f"[LSTM] Epoch {epoch:3d}/{cfg['epochs']} | "
                f"train={tr_loss:.6f}  val={val_loss:.6f} | "
                f"best_val={best_val_loss:.6f} | {elapsed:.1f}s"
            )

        if patience_counter >= cfg["patience"]:
            if verbose:
                print(f"[LSTM] Early stopping at epoch {epoch}")
            break

    # Load best checkpoint
    model.load_state_dict(torch.load(best_ckpt, map_location=DEVICE))
    model.eval()
    if verbose:
        print(f"[LSTM] Training complete. Best val loss: {best_val_loss:.6f}")
    return model, history


# ---------------------------------------------------------------------------
# PINN training
# ---------------------------------------------------------------------------

def train_pinn(
    train_loader: DataLoader,
    val_loader:   DataLoader,
    cfg:          Dict = None,
    verbose:      bool = True,
) -> Tuple[PINNDegradationModel, Dict[str, List[float]]]:
    """
    Train the PINN model.

    Returns
    -------
    model   : best-checkpoint PINNDegradationModel
    history : dict with 'train_loss', 'val_loss', 'train_data_loss',
              'train_phys_loss' lists
    """
    if cfg is None:
        cfg = DEFAULT_PINN_CFG

    torch.manual_seed(42)

    model = PINNDegradationModel(
        input_size=cfg["input_size"],
        hidden_size=cfg["hidden_size"],
        num_layers=cfg["num_layers"],
        output_size=cfg["output_size"],
        dropout=cfg["dropout"],
    ).to(DEVICE)

    criterion = PINNLoss(
        lambda_physics=cfg.get("lambda_physics", 0.5),
        w_mono=cfg.get("w_mono", 1.0),
        w_neg=cfg.get("w_neg",  1.0),
        w_jump=cfg.get("w_jump", 0.5),
        w_arr=cfg.get("w_arr",  0.5),
    )
    optimizer = Adam(model.parameters(), lr=cfg["lr"])
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    history = {
        "train_loss":      [],
        "val_loss":        [],
        "train_data_loss": [],
        "train_phys_loss": [],
    }
    best_val_loss = float("inf")
    patience_counter = 0
    best_ckpt = MODELS_DIR / "pinn_best.pt"
    t0 = time.time()

    for epoch in range(1, cfg["epochs"] + 1):
        tr_total, tr_data, tr_phys = _run_epoch_pinn(
            model, train_loader, criterion, optimizer, training=True
        )
        val_total, _, _ = _run_epoch_pinn(
            model, val_loader, criterion, optimizer, training=False
        )

        history["train_loss"].append(tr_total)
        history["val_loss"].append(val_total)
        history["train_data_loss"].append(tr_data)
        history["train_phys_loss"].append(tr_phys)

        scheduler.step(val_total)

        if val_total < best_val_loss:
            best_val_loss = val_total
            torch.save(model.state_dict(), best_ckpt)
            patience_counter = 0
        else:
            patience_counter += 1

        if verbose and (epoch % 10 == 0 or epoch == 1):
            elapsed = time.time() - t0
            print(
                f"[PINN] Epoch {epoch:3d}/{cfg['epochs']} | "
                f"train={tr_total:.6f} (data={tr_data:.6f}, phys={tr_phys:.6f}) | "
                f"val={val_total:.6f} | best={best_val_loss:.6f} | {elapsed:.1f}s"
            )

        if patience_counter >= cfg["patience"]:
            if verbose:
                print(f"[PINN] Early stopping at epoch {epoch}")
            break

    model.load_state_dict(torch.load(best_ckpt, map_location=DEVICE))
    model.eval()
    if verbose:
        print(f"[PINN] Training complete. Best val loss: {best_val_loss:.6f}")
    return model, history


# ---------------------------------------------------------------------------
# Sensitivity analysis helper
# ---------------------------------------------------------------------------

def sensitivity_analysis(
    train_loader: DataLoader,
    val_loader:   DataLoader,
    learning_rates: List[float]   = None,
    batch_sizes:    List[int]     = None,
    epochs:         int           = 20,
) -> Dict:
    """
    Train PINN models with different LR and batch sizes.
    Returns nested dict of val losses for sensitivity plot.

    Note: batch_size changes require reloading data, so we train multiple
    PINN configs using the provided loaders (lr only) and report results.
    """
    if learning_rates is None:
        learning_rates = [1e-4, 5e-4, 1e-3, 5e-3]

    results = {"lr": {}, "batch_size": {}}

    # Vary learning rate
    for lr in learning_rates:
        cfg = {**DEFAULT_PINN_CFG, "lr": lr, "epochs": epochs, "patience": epochs}
        _, hist = train_pinn(train_loader, val_loader, cfg=cfg, verbose=False)
        final_val = min(hist["val_loss"])
        results["lr"][lr] = final_val
        print(f"[Sensitivity] LR={lr:.0e}  best_val={final_val:.6f}")

    return results

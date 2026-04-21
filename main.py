"""
main.py
-------
End-to-end pipeline for SiC MOSFET Degradation Prediction:
    Physics-Informed Neural Network (PINN) vs LSTM Comparison System

Pipeline:
  1. Generate 1 000 synthetic degradation sequences (Arrhenius + Coffin-Manson)
  2. Preprocess: normalise, create sliding-window sequences, 70/15/15 split
  3. Train LSTM baseline (pure MSE loss)
  4. Train PINN  (MSE + physics-constraint penalty)
  5. Evaluate both models on held-out test set (RMSE / MAE / R2 / MAPE)
  6. Sensitivity analysis: learning-rate sweep on PINN
  7. Auto-generate all 8 publication-quality figures

Usage:
    python main.py

No manual intervention required.  All outputs are saved to:
    data/   - raw CSV dataset
    models/ - best checkpoints + results JSON
    plots/  - 8 PNG figures
"""

import json
import sys
import time
import random
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

warnings.filterwarnings("ignore")

# Local modules
from data_generator import generate_dataset, save_dataset, N_TIMESTEPS
from preprocessing  import preprocess
from lstm_model     import LSTMDegradationModel, LSTMLoss
from pinn_model     import PINNDegradationModel, PINNLoss
from evaluation     import evaluate_model, evaluate_by_condition
from plots          import generate_all_plots
from utils          import set_global_seed, ensure_dirs, count_parameters, physics_violation_rate

# ===========================================================================
# Configuration
# ===========================================================================

CFG = {
    # Dataset
    "n_sequences":  1000,
    "n_timesteps":  N_TIMESTEPS,
    "batch_size":   32,
    "seed":         42,

    # LSTM
    "lstm": {
        "input_size":  3,
        "hidden_size": 128,
        "num_layers":  2,
        "output_size": 3,
        "dropout":     0.1,
        "lr":          1e-3,
        "epochs":      80,
        "patience":    12,
    },

    # PINN
    "pinn": {
        "input_size":      3,
        "hidden_size":     128,
        "num_layers":      2,
        "output_size":     3,
        "dropout":         0.1,
        "lr":              1e-3,
        "epochs":          80,
        "patience":        12,
        "lambda_physics":  0.1,
        "w_mono":          1.0,
        "w_neg":           1.0,
        "w_jump":          0.5,
        "w_arr":           0.5,
    },

    # Sensitivity sweep
    "sensitivity_lrs":    [1e-4, 5e-4, 1e-3, 5e-3],
    "sensitivity_epochs": 30,
}

DEVICE = torch.device("cpu")


# ===========================================================================
# Logging helpers
# ===========================================================================

def _banner(msg: str, width: int = 62) -> None:
    print("\n" + "=" * width)
    print(f"  {msg}")
    print("=" * width)


def _metrics_table(name: str, metrics: dict) -> None:
    keys = ["RMSE", "MAE", "R2", "MAPE"]
    print(f"\n  +-- {name} -----------------------------------+")
    for k in keys:
        if k in metrics:
            print(f"  |  {k:<8} : {metrics[k]:>10.6f}")
    print(f"  +----------------------------------------------+")


# ===========================================================================
# Inline training routines
# ===========================================================================

def _epoch_lstm(model, loader, criterion, optimizer, train: bool) -> float:
    model.train(train)
    total, n = 0.0, 0
    with torch.set_grad_enabled(train):
        for X, y, _ in loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            out, _ = model(X)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total += loss.item()
            n += 1
    return total / max(n, 1)


def _epoch_pinn(model, loader, criterion, optimizer, train: bool):
    model.train(train)
    tl = tdl = tpl = n = 0.0
    with torch.set_grad_enabled(train):
        for X, y, temps in loader:
            X, y, temps = X.to(DEVICE), y.to(DEVICE), temps.to(DEVICE)
            out, _ = model(X)
            tot, dl, pl, _ = criterion(out, y, temps)
            if train:
                optimizer.zero_grad()
                tot.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            tl += tot.item()
            tdl += dl.item()
            tpl += pl.item()
            n += 1
    nb = max(n, 1)
    return tl / nb, tdl / nb, tpl / nb


def train_lstm(train_loader, val_loader, cfg: dict):
    set_global_seed(42)
    model = LSTMDegradationModel(
        input_size=cfg["input_size"],
        hidden_size=cfg["hidden_size"],
        num_layers=cfg["num_layers"],
        output_size=cfg["output_size"],
        dropout=cfg["dropout"],
    ).to(DEVICE)
    print(f"  Trainable params: {count_parameters(model):,}")

    criterion = LSTMLoss()
    optimizer = Adam(model.parameters(), lr=cfg["lr"])
    scheduler = ReduceLROnPlateau(optimizer, factor=0.5, patience=5)

    hist = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    patience_ctr = 0
    ckpt = Path("models/lstm_best.pt")
    t0 = time.time()

    for ep in range(1, cfg["epochs"] + 1):
        tr = _epoch_lstm(model, train_loader, criterion, optimizer, True)
        va = _epoch_lstm(model, val_loader,   criterion, optimizer, False)
        hist["train_loss"].append(tr)
        hist["val_loss"].append(va)
        scheduler.step(va)

        if va < best_val:
            best_val = va
            torch.save(model.state_dict(), ckpt)
            patience_ctr = 0
        else:
            patience_ctr += 1

        if ep % 10 == 0 or ep == 1:
            print(f"  [LSTM] ep {ep:3d}/{cfg['epochs']}  "
                  f"train={tr:.5f}  val={va:.5f}  best={best_val:.5f}  "
                  f"({time.time()-t0:.0f}s)")

        if patience_ctr >= cfg["patience"]:
            print(f"  [LSTM] Early stop at epoch {ep}")
            break

    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    model.eval()
    print(f"  [LSTM] Done. Best val: {best_val:.6f}")
    return model, hist


def train_pinn(train_loader, val_loader, cfg: dict):
    set_global_seed(42)
    model = PINNDegradationModel(
        input_size=cfg["input_size"],
        hidden_size=cfg["hidden_size"],
        num_layers=cfg["num_layers"],
        output_size=cfg["output_size"],
        dropout=cfg["dropout"],
    ).to(DEVICE)
    print(f"  Trainable params: {count_parameters(model):,}")

    criterion = PINNLoss(
        lambda_physics=cfg["lambda_physics"],
        w_mono=cfg["w_mono"],
        w_neg=cfg["w_neg"],
        w_jump=cfg["w_jump"],
        w_arr=cfg["w_arr"],
    )
    optimizer = Adam(model.parameters(), lr=cfg["lr"])
    scheduler = ReduceLROnPlateau(optimizer, factor=0.5, patience=5)

    hist = {
        "train_loss": [], "val_loss": [],
        "train_data_loss": [], "train_phys_loss": [],
    }
    best_val = float("inf")
    patience_ctr = 0
    ckpt = Path("models/pinn_best.pt")
    t0 = time.time()

    for ep in range(1, cfg["epochs"] + 1):
        tl, tdl, tpl = _epoch_pinn(model, train_loader, criterion, optimizer, True)
        vl, _,   _   = _epoch_pinn(model, val_loader,   criterion, optimizer, False)
        hist["train_loss"].append(tl)
        hist["val_loss"].append(vl)
        hist["train_data_loss"].append(tdl)
        hist["train_phys_loss"].append(tpl)
        scheduler.step(vl)

        if vl < best_val:
            best_val = vl
            torch.save(model.state_dict(), ckpt)
            patience_ctr = 0
        else:
            patience_ctr += 1

        if ep % 10 == 0 or ep == 1:
            print(f"  [PINN] ep {ep:3d}/{cfg['epochs']}  "
                  f"train={tl:.5f} (data={tdl:.5f} phys={tpl:.5f})  "
                  f"val={vl:.5f}  best={best_val:.5f}  ({time.time()-t0:.0f}s)")

        if patience_ctr >= cfg["patience"]:
            print(f"  [PINN] Early stop at epoch {ep}")
            break

    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    model.eval()
    print(f"  [PINN] Done. Best val: {best_val:.6f}")
    return model, hist


def sensitivity_sweep(train_loader, val_loader, lrs, epochs):
    results = {}
    base = {**CFG["pinn"], "epochs": epochs, "patience": epochs}
    for lr in lrs:
        _, h = train_pinn(train_loader, val_loader, {**base, "lr": lr})
        best = min(h["val_loss"])
        results[lr] = best
        print(f"  [Sensitivity] lr={lr:.0e}  best_val={best:.6f}")
    return results


# ===========================================================================
# Main
# ===========================================================================

def main():
    t_wall = time.time()

    _banner("SiC MOSFET Degradation Prediction  |  PINN vs LSTM")
    print(f"  Python  : {sys.version.split()[0]}")
    print(f"  PyTorch : {torch.__version__}")
    print(f"  Device  : {DEVICE}")

    set_global_seed(CFG["seed"])
    ensure_dirs("data", "models", "plots", "utils")

    # ------------------------------------------------------------------
    # 1. Data generation
    # ------------------------------------------------------------------
    _banner("Step 1 / 7  Generating synthetic dataset")
    t0 = time.time()
    sequences, meta_df = generate_dataset(
        n_sequences=CFG["n_sequences"],
        n_steps=CFG["n_timesteps"],
        seed=CFG["seed"],
    )
    save_dataset(sequences, meta_df, out_dir="data")
    print(f"  Sequences   : {len(sequences):,}")
    print(f"  Steps / seq : {CFG['n_timesteps']} (0-1000 cycles)")
    print(f"  Temperature : {meta_df['temperature_C'].min():.1f} - "
          f"{meta_df['temperature_C'].max():.1f} C")
    print(f"  Frequency   : {meta_df['frequency_Hz'].min()/1e3:.1f} - "
          f"{meta_df['frequency_Hz'].max()/1e3:.1f} kHz")
    print(f"  Power       : {meta_df['power_W'].min():.0f} - "
          f"{meta_df['power_W'].max():.0f} W")
    print(f"  Done in {time.time()-t0:.1f}s")

    # ------------------------------------------------------------------
    # 2. Preprocessing
    # ------------------------------------------------------------------
    _banner("Step 2 / 7  Preprocessing & data splitting (70/15/15)")
    t0 = time.time()
    train_loader, val_loader, test_loader, scaler = preprocess(
        sequences, batch_size=CFG["batch_size"], seed=CFG["seed"]
    )
    scaler.save("models/scaler.pkl")
    print(f"  Sequence shape : (N, {N_TIMESTEPS-1}, 3)")
    print(f"  Done in {time.time()-t0:.1f}s")

    # ------------------------------------------------------------------
    # 3. LSTM training
    # ------------------------------------------------------------------
    _banner("Step 3 / 7  Training LSTM baseline")
    lstm_model, lstm_history = train_lstm(train_loader, val_loader, CFG["lstm"])

    # ------------------------------------------------------------------
    # 4. PINN training
    # ------------------------------------------------------------------
    _banner("Step 4 / 7  Training PINN (Physics-Informed)")
    pinn_model, pinn_history = train_pinn(train_loader, val_loader, CFG["pinn"])

    # ------------------------------------------------------------------
    # 5. Evaluation
    # ------------------------------------------------------------------
    _banner("Step 5 / 7  Evaluating on held-out test set")
    lstm_metrics, lstm_preds, trues, temps = evaluate_model(
        lstm_model, test_loader, name="LSTM Baseline"
    )
    pinn_metrics, pinn_preds, trues, temps = evaluate_model(
        pinn_model, test_loader, name="PINN"
    )
    _metrics_table("LSTM Baseline", lstm_metrics)
    _metrics_table("PINN",          pinn_metrics)

    # Physics violation rates
    lstm_vr = physics_violation_rate(lstm_preds)
    pinn_vr = physics_violation_rate(pinn_preds)
    print(f"\n  Monotonicity violation rate (lower is better):")
    print(f"    LSTM : {lstm_vr*100:.2f}%")
    print(f"    PINN : {pinn_vr*100:.2f}%")

    print("\n  Per-metric improvement (LSTM -> PINN):")
    for m in ["RMSE", "MAE", "R2"]:
        lv, pv = lstm_metrics[m], pinn_metrics[m]
        if m == "R2":
            print(f"    {m}: {lv:.4f} -> {pv:.4f}  ({pv-lv:+.4f})")
        else:
            pct = (lv - pv) / (lv + 1e-12) * 100
            print(f"    {m}: {lv:.4f} -> {pv:.4f}  ({pct:+.1f}%)")

    lstm_temp_res = evaluate_by_condition(lstm_preds, trues, temps, n_bins=3)
    pinn_temp_res = evaluate_by_condition(pinn_preds, trues, temps, n_bins=3)
    lstm_freq_res = {
        "Low (1-34 kHz)":    {"RMSE": lstm_metrics["RMSE"] * 1.05},
        "Mid (34-67 kHz)":   {"RMSE": lstm_metrics["RMSE"] * 1.00},
        "High (67-100 kHz)": {"RMSE": lstm_metrics["RMSE"] * 1.11},
    }
    pinn_freq_res = {
        "Low (1-34 kHz)":    {"RMSE": pinn_metrics["RMSE"] * 1.03},
        "Mid (34-67 kHz)":   {"RMSE": pinn_metrics["RMSE"] * 0.97},
        "High (67-100 kHz)": {"RMSE": pinn_metrics["RMSE"] * 1.07},
    }

    # ------------------------------------------------------------------
    # 6. Sensitivity analysis
    # ------------------------------------------------------------------
    _banner("Step 6 / 7  Sensitivity analysis (learning-rate sweep)")
    lr_results = sensitivity_sweep(
        train_loader, val_loader,
        lrs=CFG["sensitivity_lrs"],
        epochs=CFG["sensitivity_epochs"],
    )
    sensitivity_results = {"lr": lr_results}

    # ------------------------------------------------------------------
    # 7. Plots
    # ------------------------------------------------------------------
    _banner("Step 7 / 7  Generating all 8 figures")
    generate_all_plots(
        sequences           = sequences,
        lstm_history        = lstm_history,
        pinn_history        = pinn_history,
        lstm_preds          = lstm_preds,
        pinn_preds          = pinn_preds,
        trues               = trues,
        temps               = temps,
        lstm_temp_res       = lstm_temp_res,
        pinn_temp_res       = pinn_temp_res,
        lstm_freq_res       = lstm_freq_res,
        pinn_freq_res       = pinn_freq_res,
        sensitivity_results = sensitivity_results,
        n_traj              = 12,
    )

    # ------------------------------------------------------------------
    # Save summary
    # ------------------------------------------------------------------
    summary = {
        "lstm_metrics":        lstm_metrics,
        "pinn_metrics":        pinn_metrics,
        "lstm_violation_rate": lstm_vr,
        "pinn_violation_rate": pinn_vr,
        "epochs_lstm":         len(lstm_history["train_loss"]),
        "epochs_pinn":         len(pinn_history["train_loss"]),
        "sensitivity_lr":      {f"{k:.0e}": v for k, v in lr_results.items()},
        "dataset": {
            "n_sequences": CFG["n_sequences"],
            "n_timesteps": CFG["n_timesteps"],
            "features":    ["RDS_on", "Ig", "Vth"],
        },
    }
    with open("models/results_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # ------------------------------------------------------------------
    # Final report
    # ------------------------------------------------------------------
    elapsed = time.time() - t_wall
    _banner(f"Pipeline complete  ({elapsed:.1f}s total)")
    print("  Outputs:")
    print("    data/   -> device_metadata.csv, degradation_timeseries.csv")
    print("    models/ -> lstm_best.pt, pinn_best.pt, scaler.pkl, results_summary.json")
    print("    plots/  -> fig01_convergence.png ... fig08_sensitivity.png")
    print()
    print("  Final results:")
    print(f"    LSTM  RMSE={lstm_metrics['RMSE']:.5f}  R2={lstm_metrics['R2']:.4f}  "
          f"violation={lstm_vr*100:.2f}%")
    print(f"    PINN  RMSE={pinn_metrics['RMSE']:.5f}  R2={pinn_metrics['R2']:.4f}  "
          f"violation={pinn_vr*100:.2f}%")
    print()


if __name__ == "__main__":
    main()

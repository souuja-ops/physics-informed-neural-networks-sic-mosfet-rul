"""
data_generator.py
-----------------
Generates synthetic, physics-informed degradation time-series for SiC MOSFETs.

Each sample:
  - Has randomised operating conditions (T, freq, power)
  - Follows Arrhenius + Coffin-Manson physics
  - Contains 1000 timesteps
  - Exhibits monotonic degradation + realistic Gaussian noise
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple

from physics_models import (
    combined_degradation_index,
    rds_on_model,
    leakage_current_model,
    vth_shift_model,
)

# Reproducibility
RNG_SEED = 42

# Dataset defaults
N_SEQUENCES     = 1000
N_TIMESTEPS     = 100      # steps per sequence (100 cycles, re-scaled to 0→1000)
CYCLE_MAX       = 1000.0   # max physical cycle count represented

# Operating condition ranges
TEMP_MIN, TEMP_MAX   = 25.0,   175.0   # °C
FREQ_MIN, FREQ_MAX   = 1e3,    100e3   # Hz
POWER_MIN, POWER_MAX = 10.0,   1000.0  # W

# Noise levels (as fraction of signal range)
NOISE_FRAC = 0.02


def _ensure_monotonic(arr: np.ndarray) -> np.ndarray:
    """Enforce monotonically non-decreasing values via cumulative maximum."""
    return np.maximum.accumulate(arr)


def generate_single_sequence(
    temperature_C: float,
    frequency_Hz: float,
    power_W: float,
    n_steps: int = N_TIMESTEPS,
    cycle_max: float = CYCLE_MAX,
    rng: np.random.Generator = None,
) -> dict:
    """
    Generate one device's degradation trajectory.

    Parameters
    ----------
    temperature_C : float  Operating temperature (°C)
    frequency_Hz  : float  Switching frequency (Hz)
    power_W       : float  Power load (W)
    n_steps       : int    Number of time steps
    cycle_max     : float  Maximum cycle count represented

    Returns
    -------
    dict with keys:
        time_steps, RDS_on, Ig, Vth, temperature, frequency, power,
        degradation_index, RUL
    """
    if rng is None:
        rng = np.random.default_rng(RNG_SEED)

    # Time axis (0 → cycle_max)
    time_steps = np.linspace(0.0, cycle_max, n_steps)

    # Temperature swing for Coffin-Manson (power dissipation → ΔT)
    # Simplified: ΔT scales with power and is limited by cooling
    thermal_resistance = 0.05  # K/W  (example value)
    delta_T = thermal_resistance * power_W
    delta_T = np.clip(delta_T, 5.0, 80.0)

    # Arrhenius pre-factor: scales with switching frequency (higher f → more switching losses)
    A0 = 0.1 + (frequency_Hz / FREQ_MAX) * 0.9  # range [0.1, 1.0]

    # Combined degradation index D(t) ∈ [0, 1)
    D = combined_degradation_index(
        temperature_C=temperature_C,
        delta_T=delta_T,
        time_steps=time_steps,
        w_arrhenius=0.6,
        w_coffin=0.4,
    )
    # Scale by A0 and clip
    D = np.clip(D * A0, 0.0, 0.999)

    # Physical feature trajectories
    RDS = rds_on_model(D)    # mΩ
    Ig  = leakage_current_model(D)  # A
    Vth = vth_shift_model(D)       # V

    # Add Gaussian noise (physically: measurement noise + stochastic processes)
    noise_scale_rds = NOISE_FRAC * (RDS.max() - RDS.min() + 1e-9)
    noise_scale_ig  = NOISE_FRAC * (Ig.max()  - Ig.min()  + 1e-9)
    noise_scale_vth = NOISE_FRAC * (abs(Vth.max() - Vth.min()) + 1e-9)

    RDS = RDS + rng.normal(0, noise_scale_rds, size=RDS.shape)
    Ig  = Ig  + rng.normal(0, noise_scale_ig,  size=Ig.shape)
    Vth = Vth + rng.normal(0, noise_scale_vth, size=Vth.shape)

    # Re-enforce monotonicity after noise (physical constraint)
    RDS = _ensure_monotonic(RDS)
    Ig  = _ensure_monotonic(Ig)
    # Vth decreases (more negative) monotonically
    Vth = -_ensure_monotonic(-Vth)

    # Clip to physically valid ranges
    RDS = np.clip(RDS, 10.0, 55.0)
    Ig  = np.clip(Ig, 1e-10, 2e-5)
    Vth = np.clip(Vth, 2.0, 3.1)

    # Remaining Useful Life = (1 - D) * cycle_max  (in cycles)
    RUL = (1.0 - D) * cycle_max

    return {
        "time_steps":        time_steps,
        "RDS_on":            RDS,          # shape (n_steps,)
        "Ig":                Ig,
        "Vth":               Vth,
        "degradation_index": D,
        "RUL":               RUL,
        "temperature":       temperature_C,
        "frequency":         frequency_Hz,
        "power":             power_W,
        "delta_T":           delta_T,
    }


def generate_dataset(
    n_sequences: int = N_SEQUENCES,
    n_steps: int = N_TIMESTEPS,
    seed: int = RNG_SEED,
) -> Tuple[list, pd.DataFrame]:
    """
    Generate n_sequences device degradation trajectories.

    Returns
    -------
    sequences : list of dicts (each dict = one device trajectory)
    meta_df   : pd.DataFrame with per-device operating conditions & scalar stats
    """
    rng = np.random.default_rng(seed)

    # Sample operating conditions
    temperatures = rng.uniform(TEMP_MIN, TEMP_MAX, n_sequences)
    frequencies  = rng.uniform(FREQ_MIN, FREQ_MAX, n_sequences)
    powers       = rng.uniform(POWER_MIN, POWER_MAX, n_sequences)

    sequences = []
    meta_rows = []

    for i in range(n_sequences):
        seq = generate_single_sequence(
            temperature_C=temperatures[i],
            frequency_Hz=frequencies[i],
            power_W=powers[i],
            n_steps=n_steps,
            rng=rng,
        )
        sequences.append(seq)

        meta_rows.append({
            "device_id":     i,
            "temperature_C": temperatures[i],
            "frequency_Hz":  frequencies[i],
            "power_W":       powers[i],
            "delta_T":       seq["delta_T"],
            "final_RDS_on":  seq["RDS_on"][-1],
            "final_Ig":      seq["Ig"][-1],
            "final_Vth":     seq["Vth"][-1],
            "final_D":       seq["degradation_index"][-1],
            "final_RUL":     seq["RUL"][-1],
        })

    meta_df = pd.DataFrame(meta_rows)
    return sequences, meta_df


def save_dataset(sequences: list, meta_df: pd.DataFrame, out_dir: str = "data") -> None:
    """Persist dataset to disk."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    meta_df.to_csv(out_path / "device_metadata.csv", index=False)

    # Flatten all sequences to a long-form CSV
    rows = []
    for i, seq in enumerate(sequences):
        n = len(seq["time_steps"])
        for t in range(n):
            rows.append({
                "device_id":     i,
                "timestep":      t,
                "cycle":         seq["time_steps"][t],
                "RDS_on":        seq["RDS_on"][t],
                "Ig":            seq["Ig"][t],
                "Vth":           seq["Vth"][t],
                "degradation_index": seq["degradation_index"][t],
                "RUL":           seq["RUL"][t],
                "temperature_C": seq["temperature"],
                "frequency_Hz":  seq["frequency"],
                "power_W":       seq["power"],
            })
    pd.DataFrame(rows).to_csv(out_path / "degradation_timeseries.csv", index=False)
    print(f"[DataGenerator] Saved {len(sequences)} sequences to '{out_dir}/'")


if __name__ == "__main__":
    seqs, meta = generate_dataset(n_sequences=100, n_steps=N_TIMESTEPS)
    save_dataset(seqs, meta)
    print(meta.describe())

"""
physics_models.py
-----------------
Physics-based degradation models for SiC MOSFET lifetime prediction.

Implements:
- Arrhenius thermal activation model
- Coffin-Manson thermal cycling fatigue model
- Physics constraint checks for PINN training
"""

import numpy as np

# Physical constants
BOLTZMANN_eV = 8.617333e-5   # eV / K
ACTIVATION_ENERGY = 0.8       # eV  (typical for SiC gate oxide degradation)
KELVIN_OFFSET = 273.15


# ---------------------------------------------------------------------------
# 1. Arrhenius Model
# ---------------------------------------------------------------------------

def arrhenius_rate(temperature_C: float, A0: float = 1.0) -> float:
    """
    Compute Arrhenius degradation rate.

    Rate = A0 * exp(-Ea / (k_B * T))

    Parameters
    ----------
    temperature_C : float
        Temperature in Celsius.
    A0 : float
        Pre-exponential factor (device constant).

    Returns
    -------
    float
        Degradation rate (1/cycle).
    """
    T_K = temperature_C + KELVIN_OFFSET
    rate = A0 * np.exp(-ACTIVATION_ENERGY / (BOLTZMANN_eV * T_K))
    return rate


def arrhenius_degradation(
    temperature_C: float,
    time_steps: np.ndarray,
    A0: float = 1.0,
) -> np.ndarray:
    """
    Compute cumulative Arrhenius degradation over a time array.

    D(t) = 1 - exp(-rate * t)   (0 → 1 monotonic)

    Parameters
    ----------
    temperature_C : float
    time_steps    : np.ndarray  shape (T,)
    A0            : float

    Returns
    -------
    np.ndarray  shape (T,), values in [0, 1)
    """
    rate = arrhenius_rate(temperature_C, A0)
    degradation = 1.0 - np.exp(-rate * time_steps)
    return degradation


# ---------------------------------------------------------------------------
# 2. Coffin-Manson Model
# ---------------------------------------------------------------------------

def coffin_manson_cycles_to_failure(
    delta_T: float,
    C: float = 1.0,
    n: float = 2.0,
) -> float:
    """
    Estimate cycles to failure using the Coffin-Manson relation.

    N_f = C / (ΔT)^n

    Parameters
    ----------
    delta_T : float
        Temperature swing (°C) per thermal cycle.
    C       : float
        Coffin-Manson coefficient.
    n       : float
        Coffin-Manson exponent (2 is typical for solder/metals).

    Returns
    -------
    float
        Predicted number of cycles to failure.
    """
    if delta_T <= 0:
        return np.inf
    N_f = C / (delta_T ** n)
    return max(N_f, 1.0)


def coffin_manson_damage_per_cycle(delta_T: float, C: float = 1.0, n: float = 2.0) -> float:
    """Damage fraction per thermal cycle (Miner's rule: 1/N_f)."""
    N_f = coffin_manson_cycles_to_failure(delta_T, C, n)
    return 1.0 / N_f


def coffin_manson_cumulative_damage(
    delta_T: float,
    time_steps: np.ndarray,
    C: float = 1.0,
    n: float = 2.0,
) -> np.ndarray:
    """
    Cumulative Coffin-Manson damage D(t) = t * damage_per_cycle, clipped to [0, 1].

    Parameters
    ----------
    delta_T    : float
    time_steps : np.ndarray  shape (T,)

    Returns
    -------
    np.ndarray  shape (T,)
    """
    d = coffin_manson_damage_per_cycle(delta_T, C, n)
    damage = np.clip(d * time_steps, 0.0, 1.0)
    return damage


# ---------------------------------------------------------------------------
# 3. Combined Degradation Model
# ---------------------------------------------------------------------------

def combined_degradation_index(
    temperature_C: float,
    delta_T: float,
    time_steps: np.ndarray,
    w_arrhenius: float = 0.6,
    w_coffin: float = 0.4,
) -> np.ndarray:
    """
    Weighted combination of Arrhenius and Coffin-Manson degradation.

    D_total(t) = w_a * D_arr(t) + w_c * D_cm(t)

    Returns
    -------
    np.ndarray  shape (T,), monotonically increasing, in [0, 1)
    """
    d_arr = arrhenius_degradation(temperature_C, time_steps)
    d_cm  = coffin_manson_cumulative_damage(delta_T, time_steps)
    d_total = w_arrhenius * d_arr + w_coffin * d_cm
    return np.clip(d_total, 0.0, 1.0)


# ---------------------------------------------------------------------------
# 4. MOSFET Feature Models
# ---------------------------------------------------------------------------

def rds_on_model(
    degradation_index: np.ndarray,
    rds0: float = 10.0,   # mΩ  (fresh device)
    rds_max: float = 50.0, # mΩ  (end-of-life)
) -> np.ndarray:
    """
    On-state resistance as a function of degradation index.

    RDS(t) = RDS_0 + (RDS_max - RDS_0) * D(t)

    Parameters
    ----------
    degradation_index : np.ndarray  D(t) in [0, 1]
    rds0              : float       fresh-device RDS_on (mΩ)
    rds_max           : float       EoL RDS_on (mΩ)

    Returns
    -------
    np.ndarray  (mΩ), monotonically increasing
    """
    return rds0 + (rds_max - rds0) * degradation_index


def leakage_current_model(
    degradation_index: np.ndarray,
    ig0: float = 1e-9,    # A  (fresh)
    ig_max: float = 1e-5, # A  (EoL)
) -> np.ndarray:
    """
    Gate leakage current via exponential model.

    Ig(t) = Ig0 * exp(k * D(t))   where k = ln(Ig_max / Ig0)

    Returns
    -------
    np.ndarray  (A)
    """
    k = np.log(ig_max / ig0)
    return ig0 * np.exp(k * degradation_index)


def vth_shift_model(
    degradation_index: np.ndarray,
    vth0: float = 3.0,      # V  (fresh threshold voltage)
    delta_vth_max: float = -0.8,  # V  (negative shift at EoL)
) -> np.ndarray:
    """
    Threshold voltage shift (typically negative for SiC).

    Vth(t) = Vth0 + delta_Vth_max * D(t)

    Returns
    -------
    np.ndarray  (V)
    """
    return vth0 + delta_vth_max * degradation_index


# ---------------------------------------------------------------------------
# 5. Physics Constraint Checks (used by PINN loss)
# ---------------------------------------------------------------------------

def check_monotonicity_violation(predictions: "torch.Tensor") -> "torch.Tensor":
    """
    Return element-wise penalty for non-monotonic increases along time axis.

    predictions : Tensor shape (batch, seq_len, features)
    Returns     : Tensor scalar penalty
    """
    import torch
    # diff along time dimension
    diff = predictions[:, 1:, :] - predictions[:, :-1, :]
    # penalise negative diffs (decreases)
    violation = torch.clamp(-diff, min=0.0)
    return violation.mean()


def check_negative_value_violation(predictions: "torch.Tensor") -> "torch.Tensor":
    """Penalise any predicted negative values."""
    import torch
    violation = torch.clamp(-predictions, min=0.0)
    return violation.mean()


def check_jump_violation(
    predictions: "torch.Tensor",
    max_relative_jump: float = 0.10,
) -> "torch.Tensor":
    """
    Penalise jumps larger than max_relative_jump * current_value per step.

    predictions : Tensor shape (batch, seq_len, features)
    """
    import torch
    current  = predictions[:, :-1, :]
    next_val = predictions[:, 1:, :]
    rel_jump = torch.abs(next_val - current) / (torch.abs(current) + 1e-8)
    violation = torch.clamp(rel_jump - max_relative_jump, min=0.0)
    return violation.mean()


def check_arrhenius_trend_violation(
    predictions: "torch.Tensor",
    temperatures: "torch.Tensor",
) -> "torch.Tensor":
    """
    Penalise cases where higher temperature sequences show lower degradation
    than lower temperature sequences at the same time step.

    predictions  : Tensor shape (batch, seq_len, features)
    temperatures : Tensor shape (batch,)

    Soft constraint: sort batch by temperature, check that mean prediction
    at each time step is monotone w.r.t. temperature.
    """
    import torch
    # mean over features → shape (batch, seq_len)
    mean_pred = predictions.mean(dim=-1)
    # mean over time → shape (batch,)
    device_mean = mean_pred.mean(dim=-1)
    # sort by temperature
    sorted_idx = torch.argsort(temperatures)
    sorted_temp = temperatures[sorted_idx]
    sorted_deg  = device_mean[sorted_idx]
    # penalty: higher temp should have >= degradation
    diff_temp = sorted_temp[1:] - sorted_temp[:-1]   # positive
    diff_deg  = sorted_deg[1:]  - sorted_deg[:-1]    # should be >= 0
    # only penalise where temp increases but deg decreases
    mask = diff_temp > 0
    violation = torch.clamp(-diff_deg[mask], min=0.0)
    if violation.numel() == 0:
        return torch.tensor(0.0, device=predictions.device)
    return violation.mean()

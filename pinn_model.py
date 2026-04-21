"""
pinn_model.py
-------------
Physics-Informed Neural Network (PINN) for SiC MOSFET degradation prediction.

Same LSTM backbone as the baseline, but augmented with a composite loss that
enforces physical constraints during training:
    - Monotonic degradation
    - No negative values
    - No unrealistic step jumps
    - Arrhenius temperature-ordering consistency
"""

import torch
import torch.nn as nn
from typing import Tuple

from lstm_model import LSTMDegradationModel
from physics_models import (
    check_monotonicity_violation,
    check_negative_value_violation,
    check_jump_violation,
    check_arrhenius_trend_violation,
)


# ---------------------------------------------------------------------------
# PINN model (identical architecture to LSTM)
# ---------------------------------------------------------------------------

class PINNDegradationModel(LSTMDegradationModel):
    """
    Physics-Informed LSTM for degradation prediction.

    Inherits the same architecture as LSTMDegradationModel.
    The physics are enforced through PINNLoss, not the architecture itself.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)


# ---------------------------------------------------------------------------
# PINN composite loss
# ---------------------------------------------------------------------------

class PINNLoss(nn.Module):
    """
    Composite loss:

        L_total = L_data + lambda_physics * L_physics

    L_physics = w_mono   * monotonicity_violation
              + w_neg    * negative_value_violation
              + w_jump   * jump_violation
              + w_arr    * arrhenius_trend_violation

    Parameters
    ----------
    lambda_physics  : float   Weight on the total physics penalty (default 0.5)
    w_mono          : float   Sub-weight for monotonicity (default 1.0)
    w_neg           : float   Sub-weight for negative values (default 1.0)
    w_jump          : float   Sub-weight for unrealistic jumps (default 0.5)
    w_arr           : float   Sub-weight for Arrhenius ordering (default 0.5)
    max_jump        : float   Max allowed relative jump per step (default 0.10)
    """

    def __init__(
        self,
        lambda_physics: float = 0.5,
        w_mono:         float = 1.0,
        w_neg:          float = 1.0,
        w_jump:         float = 0.5,
        w_arr:          float = 0.5,
        max_jump:       float = 0.10,
    ):
        super().__init__()
        self.lambda_physics = lambda_physics
        self.w_mono  = w_mono
        self.w_neg   = w_neg
        self.w_jump  = w_jump
        self.w_arr   = w_arr
        self.max_jump = max_jump
        self.mse = nn.MSELoss()

    # ------------------------------------------------------------------
    def data_loss(
        self,
        predictions: torch.Tensor,
        targets:     torch.Tensor,
    ) -> torch.Tensor:
        return self.mse(predictions, targets)

    # ------------------------------------------------------------------
    def physics_loss(
        self,
        predictions: torch.Tensor,
        temperatures: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute physics constraint penalties.

        predictions  : (batch, seq_len, features)
        temperatures : (batch,)

        Returns
        -------
        total_physics_loss : scalar Tensor
        breakdown          : dict of individual penalty values (for logging)
        """
        mono = check_monotonicity_violation(predictions)
        neg  = check_negative_value_violation(predictions)
        jump = check_jump_violation(predictions, self.max_jump)
        arr  = check_arrhenius_trend_violation(predictions, temperatures)

        total = (
            self.w_mono * mono
            + self.w_neg  * neg
            + self.w_jump * jump
            + self.w_arr  * arr
        )

        breakdown = {
            "mono": mono.item(),
            "neg":  neg.item(),
            "jump": jump.item(),
            "arr":  arr.item(),
        }
        return total, breakdown

    # ------------------------------------------------------------------
    def forward(
        self,
        predictions:  torch.Tensor,
        targets:      torch.Tensor,
        temperatures: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """
        Parameters
        ----------
        predictions  : (batch, seq_len, features)
        targets      : (batch, seq_len, features)
        temperatures : (batch,)

        Returns
        -------
        total_loss, data_loss_val, physics_loss_val, breakdown_dict
        """
        L_data = self.data_loss(predictions, targets)
        L_phys, breakdown = self.physics_loss(predictions, temperatures)

        L_total = L_data + self.lambda_physics * L_phys

        return L_total, L_data, L_phys, breakdown


if __name__ == "__main__":
    model = PINNDegradationModel()
    print(model)
    print(f"Trainable parameters: {model.count_parameters():,}")

    x_dummy = torch.randn(8, 99, 3)
    out, _ = model(x_dummy)
    print(f"Output shape: {out.shape}")

    criterion = PINNLoss(lambda_physics=0.5)
    temps = torch.rand(8) * 150 + 25
    tgt   = torch.randn(8, 99, 3)
    total, dl, pl, bd = criterion(out, tgt, temps)
    print(f"total={total.item():.4f}  data={dl.item():.4f}  phys={pl.item():.4f}")
    print("Breakdown:", bd)

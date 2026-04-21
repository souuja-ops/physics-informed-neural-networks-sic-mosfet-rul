"""
lstm_model.py
-------------
Baseline LSTM model for SiC MOSFET degradation prediction.

Architecture:
    Input  → LSTM (2 layers, hidden=128) → Dropout → Linear → Output
    Input size : 3 (RDS_on, Ig, Vth)
    Output size: 3 (next-step predictions)
"""

import torch
import torch.nn as nn
from typing import Tuple


class LSTMDegradationModel(nn.Module):
    """
    Stacked LSTM for next-step degradation prediction.

    Parameters
    ----------
    input_size  : int   Number of input features (default 3)
    hidden_size : int   LSTM hidden dimension     (default 128)
    num_layers  : int   Number of stacked LSTM layers (default 2)
    output_size : int   Number of output features (default 3)
    dropout     : float Dropout probability between LSTM layers (default 0.1)
    """

    def __init__(
        self,
        input_size:  int   = 3,
        hidden_size: int   = 128,
        num_layers:  int   = 2,
        output_size: int   = 3,
        dropout:     float = 0.1,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.dropout = nn.Dropout(p=dropout)

        self.fc = nn.Linear(hidden_size, output_size)

    # ------------------------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,
        hidden: Tuple[torch.Tensor, torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass.

        Parameters
        ----------
        x      : Tensor  (batch, seq_len, input_size)
        hidden : tuple of (h_n, c_n) or None

        Returns
        -------
        out    : Tensor  (batch, seq_len, output_size)
        hidden : tuple   updated hidden state
        """
        lstm_out, hidden = self.lstm(x, hidden)       # (B, T, H)
        lstm_out = self.dropout(lstm_out)
        out = self.fc(lstm_out)                        # (B, T, output_size)
        return out, hidden

    # ------------------------------------------------------------------
    def init_hidden(
        self,
        batch_size: int,
        device: torch.device = torch.device("cpu"),
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Zero-initialise hidden state."""
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)
        return h0, c0

    # ------------------------------------------------------------------
    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Loss function (pure MSE for LSTM baseline)
# ---------------------------------------------------------------------------

class LSTMLoss(nn.Module):
    """Simple MSE loss for the baseline LSTM."""

    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        return self.mse(predictions, targets)


if __name__ == "__main__":
    model = LSTMDegradationModel()
    print(model)
    print(f"Trainable parameters: {model.count_parameters():,}")

    x_dummy = torch.randn(8, 99, 3)
    out, _ = model(x_dummy)
    print(f"Output shape: {out.shape}")   # expect (8, 99, 3)

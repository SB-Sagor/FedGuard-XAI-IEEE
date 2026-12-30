"""Baseline neural architectures matching Hasan et al. (2026), Section 3.5."""
import torch
import torch.nn as nn


class Simple2NN(nn.Module):
    """Simple 2-Layer Neural Network (Input -> Hidden ReLU -> Softmax/Logits)."""

    def __init__(self, in_dim: int, hidden_dim: int = 64, num_classes: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TabTF(nn.Module):
    """Tabular Transformer matching Hasan et al. (2026), Section 3.5.

    - Projects input features into a 128-dim embedding space (no positional encoding)
    - 2 TransformerEncoder layers with 4 attention heads, dim_feedforward=128, dropout=0.1
    - Linear classification head to num_classes logits.
    """

    def __init__(
        self,
        in_dim: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_ff: int = 128,
        dropout: float = 0.1,
        num_classes: int = 2,
    ):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            activation="relu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Shape: (B, 1, d_model) — mirrors linear projection of tabular vector without PE
        z = self.input_proj(x).unsqueeze(1)
        z = self.encoder(z).squeeze(1)
        return self.head(z)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_size_kb(model: nn.Module) -> float:
    """Float32 model size in kilobytes (KB)."""
    return count_parameters(model) * 4.0 / 1024.0

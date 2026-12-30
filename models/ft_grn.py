"""FT-GRN: Feature-Tokenized Gated Residual Network with Intrinsic Gated Feature Attention."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedResidualBlock(nn.Module):
    """Lightweight GLU + LayerNorm + Residual block resilient to Non-IID drift."""

    def __init__(self, d_hidden: int, dropout: float = 0.15):
        super().__init__()
        self.norm = nn.LayerNorm(d_hidden)
        self.fc_in = nn.Linear(d_hidden, d_hidden * 2)
        self.dropout = nn.Dropout(dropout)
        self.fc_out = nn.Linear(d_hidden, d_hidden)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        residual = h
        z = self.norm(h)
        u, v = self.fc_in(z).chunk(2, dim=-1)
        z = u * torch.sigmoid(v)  # Gated Linear Unit (GLU)
        z = self.dropout(z)
        z = self.fc_out(z)
        return residual + z


class FTGRN(nn.Module):
    """Feature-Tokenized Gated Residual Network with Intrinsic GFA.

    Key innovations over Hasan et al.'s 2NN and TabTF:
    1. Per-feature affine tokenization maps each scalar attribute x_j into R^{d_token}
       preserving feature identity for interpretability and heavy-tail stability.
    2. Intrinsic Gated Feature Attention (GFA) computes instance-conditioned
       feature importance gates g(x) in the probability simplex Delta^{d-1},
       weighting tokens BEFORE nonlinear mixing and exposing exact attributions.
    3. Compact Gated Residual Blocks (LayerNorm + GLU + Residual skip) avoid
       the quadratic attention cost and extreme client-drift oscillations of TabTF.
    """

    def __init__(
        self,
        in_dim: int,
        d_token: int = 8,
        d_hidden: int = 64,
        num_blocks: int = 2,
        dropout: float = 0.15,
        gate_temp: float = 1.0,
        num_classes: int = 2,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.d_token = d_token
        self.gate_temp = gate_temp

        # Per-feature affine tokenizer: e_j = x_j * w_j + b_j
        self.tok_weight = nn.Parameter(torch.randn(in_dim, d_token) * 0.08)
        self.tok_bias = nn.Parameter(torch.zeros(in_dim, d_token))

        # Intrinsic Gated Feature Attention (GFA)
        gate_mid = max(32, min(64, in_dim * 2))
        self.gate_net = nn.Sequential(
            nn.Linear(in_dim, gate_mid),
            nn.SiLU(),
            nn.Linear(gate_mid, in_dim),
        )

        # Projection from gated feature tokens to compact hidden space
        self.proj = nn.Sequential(
            nn.Linear(in_dim * d_token, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

        # Direct linear skip from raw scaled features for smooth low-variance gradients
        self.linear_skip = nn.Linear(in_dim, d_hidden)

        # Stacked Gated Residual Blocks
        self.blocks = nn.ModuleList(
            [GatedResidualBlock(d_hidden, dropout=dropout) for _ in range(num_blocks)]
        )

        self.out_norm = nn.LayerNorm(d_hidden)
        self.head = nn.Linear(d_hidden, num_classes)

    def forward(self, x: torch.Tensor, return_gates: bool = False):
        # Tokenize: (B, F, d_token)
        tokens = x.unsqueeze(-1) * self.tok_weight.unsqueeze(0) + self.tok_bias.unsqueeze(0)

        # Instance-conditioned GFA gates: (B, F), sum_j g_j = 1
        gate_logits = self.gate_net(x) / self.gate_temp
        gates = F.softmax(gate_logits, dim=-1)

        # Scale tokens by (F * g_j) so mean gate magnitude stays ~1.0
        gated_tokens = tokens * (self.in_dim * gates).unsqueeze(-1)
        flat = gated_tokens.reshape(x.size(0), -1)

        h = self.proj(flat) + 0.5 * self.linear_skip(x)
        for blk in self.blocks:
            h = blk(h)

        logits = self.head(self.out_norm(h))
        if return_gates:
            return logits, gates
        return logits

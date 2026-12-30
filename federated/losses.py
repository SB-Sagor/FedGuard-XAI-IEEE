"""Loss functions for imbalanced, severely skewed Non-IID FL clients."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LogitAdjustedFocalLoss(nn.Module):
    """Client-local Smoothed Logit-Adjusted Focal Loss with Absent-Class Guard.

    Addresses three compounding failures in Hasan et al. (2026):
    1. Majority-class collapse under label skew: applies a smoothed logit adjustment
       margin using the local prior pi_k(c) = (n_{k,c} + beta) / (n_k + C*beta) so
       single-class clients at Dirichlet alpha=0.01 never yield -inf margins.
    2. Absent-class hyperplane erasure (FedRS-inspired): when a client has zero
       samples of class c (common at alpha=0.01), dampening that absent class's
       raw logit gradient prevents single-class clients from slamming global fraud
       weights toward -infinity.
    3. Hard-example emphasis: focal modulation (1 - p_t)^gamma concentrates gradients
       on subtle phishing/mimicking accounts rather than trivial legitimate wallets.
    """

    def __init__(
        self,
        class_counts: torch.Tensor,
        tau: float = 0.5,
        gamma: float = 1.5,
        smooth_beta: float = 2.0,
        global_prior: torch.Tensor | None = None,
        absent_scale: float = 0.4,
    ):
        super().__init__()
        counts = class_counts.float().clamp(min=0.0)
        num_classes = counts.numel()
        if global_prior is None:
            prior = (counts + smooth_beta) / (counts.sum() + num_classes * smooth_beta)
        else:
            local_prior = (counts + smooth_beta) / (counts.sum() + num_classes * smooth_beta)
            prior = 0.85 * local_prior + 0.15 * global_prior.float()

        log_prior = torch.log(prior.clamp(min=1e-4))
        self.register_buffer("logit_adj", tau * log_prior)
        # FedRS-inspired scaling factor: 1.0 for present classes, absent_scale for absent classes
        restrict = torch.where(counts > 0, torch.ones_like(counts), torch.full_like(counts, absent_scale))
        self.register_buffer("restrict_scale", restrict)
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        scaled_logits = logits * self.restrict_scale.to(logits.device)
        adj_logits = scaled_logits + self.logit_adj.to(logits.device)
        log_probs = F.log_softmax(adj_logits, dim=-1)
        probs = log_probs.exp()

        idx = targets.long().view(-1, 1)
        log_pt = log_probs.gather(1, idx).squeeze(1)
        pt = probs.gather(1, idx).squeeze(1)

        focal_weight = (1.0 - pt).clamp(min=0.0) ** self.gamma
        loss = -focal_weight * log_pt
        return loss.mean()

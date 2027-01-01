"""Unified Federated Learning Engine: FedAvg, FedProx, FedLA-Prox, TrustTrim, DP & Attacks."""
import math
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from models.baselines import Simple2NN, TabTF, count_parameters, model_size_kb
from models.ft_grn import FTGRN
from federated.losses import LogitAdjustedFocalLoss


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(model_name: str, in_dim: int) -> nn.Module:
    name = model_name.lower()
    if name == "2nn":
        return Simple2NN(in_dim=in_dim, hidden_dim=64, num_classes=2)
    if name == "tabtf":
        return TabTF(in_dim=in_dim, d_model=128, nhead=4, num_layers=2, dim_ff=128, dropout=0.1)
    if name == "ft_grn":
        return FTGRN(in_dim=in_dim, d_token=8, d_hidden=64, num_blocks=2, dropout=0.15)
    raise ValueError(f"Unknown model_name: {model_name}")


def get_flat_params(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.data.detach().reshape(-1) for p in model.parameters()]).clone()


def set_flat_params(model: nn.Module, flat: torch.Tensor) -> None:
    offset = 0
    with torch.no_grad():
        for p in model.parameters():
            numel = p.numel()
            p.data.copy_(flat[offset : offset + numel].view_as(p))
            offset += numel


def _compute_rdp_epsilon(
    sigma: float,
    sample_rate: float,
    steps: int,
    delta: float = 1e-4,
) -> float:
    """Subsampled Gaussian RDP -> (epsilon, delta)-DP accounting (conservative upper bound).

    Uses the standard analytical bound for Poisson subsampled Gaussian mechanism
    (Mironov et al. 2019; Abadi et al. 2016) over orders lambda in [2..128].
    """
    if sigma <= 0.0:
        return float("inf")
    orders = np.arange(2, 129, dtype=np.float64)
    if sample_rate >= 1.0 - 1e-9:
        rdp_per_step = orders / (2.0 * sigma * sigma)
    else:
        # Tight Poisson-subsampled Gaussian RDP bound via log-sum-exp over binomial terms
        rdp_per_step = np.zeros_like(orders)
        log_q = math.log(sample_rate)
        log_1mq = math.log(1.0 - sample_rate)
        for i, alpha in enumerate(orders):
            a = int(alpha)
            terms = []
            for k in range(a + 1):
                log_comb = (
                    math.lgamma(a + 1) - math.lgamma(k + 1) - math.lgamma(a - k + 1)
                )
                log_term = (
                    log_comb
                    + k * log_q
                    + (a - k) * log_1mq
                    + (k * k - k) / (2.0 * sigma * sigma)
                )
                terms.append(log_term)
            m = max(terms)
            lse = m + math.log(sum(math.exp(t - m) for t in terms))
            rdp_per_step[i] = lse / (alpha - 1.0)
    rdp_total = steps * rdp_per_step
    epsilons = rdp_total + math.log(1.0 / delta) / (orders - 1.0)
    return float(np.min(epsilons))


def calibrate_sigma_for_epsilon(
    target_epsilon: float,
    sample_rate: float,
    steps: int,
    delta: float = 1e-4,
) -> float:
    """Binary search noise multiplier sigma so RDP epsilon <= target_epsilon."""
    if math.isinf(target_epsilon):
        return 0.0
    lo, hi = 0.05, 50.0
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        eps = _compute_rdp_epsilon(mid, sample_rate, steps, delta)
        if eps > target_epsilon:
            lo = mid
        else:
            hi = mid
    return float(hi)


def evaluate_predictions(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """Compute BOTH minority-fraud metrics and Hasan et al.'s weighted metrics."""
    y_pred = (probs >= threshold).astype(np.int64)
    acc = float(accuracy_score(y_true, y_pred))
    f_prec = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    f_rec = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    f_f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    w_prec = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    w_rec = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    w_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    mcc = float(matthews_corrcoef(y_true, y_pred))
    try:
        roc_auc = float(roc_auc_score(y_true, probs))
    except ValueError:
        roc_auc = 0.5
    try:
        pr_auc = float(average_precision_score(y_true, probs))
    except ValueError:
        pr_auc = float(y_true.mean())
    try:
        fpr, tpr, _ = roc_curve(y_true, probs)
        valid = np.where(tpr >= 0.95)[0]
        fpr95 = float(fpr[valid[0]]) if len(valid) > 0 else 1.0
    except ValueError:
        fpr95 = 1.0

    return {
        "accuracy": acc,
        "fraud_precision": f_prec,
        "fraud_recall": f_rec,
        "fraud_f1": f_f1,
        "weighted_precision": w_prec,
        "weighted_recall": w_rec,
        "weighted_f1": w_f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "mcc": mcc,
        "fpr_at_95_tpr": fpr95,
    }


@torch.no_grad()
def predict_proba(model: nn.Module, X_tensor: torch.Tensor, batch_size: int = 1024) -> np.ndarray:
    model.eval()
    preds = []
    for i in range(0, X_tensor.size(0), batch_size):
        logits = model(X_tensor[i : i + batch_size])
        p = F.softmax(logits, dim=-1)[:, 1]
        preds.append(p.cpu().numpy())
    return np.concatenate(preds, axis=0)


def _aggregate_trust_trim(
    deltas: List[torch.Tensor],
    sizes: List[int],
    cosine_power: float = 1.5,
    norm_clip_mult: float = 2.0,
    trim_beta: float = 0.1,
    dp_clip: Optional[float] = None,
) -> Tuple[torch.Tensor, float, torch.Tensor]:
    """TrustTrim Byzantine-robust aggregation.

    1. Stack client deltas D in R^{M x P} and apply adaptive norm clipping R.
    2. Compute coordinate-wise median reference m = median(D_clipped) and cosine alignment.
    3. Score each client: s_k = max(0, cos(d_hat_k, m)) ** cosine_power.
       Sign-flipping / poisoned gradients get s_k = 0 and are neutralized.
    4. Use damped sublinear size weighting sqrt(n_k) so neither a single giant normal-only
       client wipes out minority clients nor tiny noisy clients hijack the global model.
    5. Blend trusted weighted average (75%) with coordinate-wise trimmed mean (25%).
    """
    stack = torch.stack(deltas, dim=0)  # (M, P)
    M = stack.size(0)
    norms = stack.norm(dim=1)  # (M,)
    med_norm = float(torch.median(norms).item())
    if dp_clip is not None:
        clip_r = dp_clip
    else:
        clip_r = max(1e-4, norm_clip_mult * med_norm)

    scale = torch.clamp(clip_r / (norms + 1e-8), max=1.0).unsqueeze(1)
    clipped = stack * scale

    ref = torch.median(clipped, dim=0).values
    ref_norm = ref.norm().clamp(min=1e-8)
    cl_norms = clipped.norm(dim=1).clamp(min=1e-8)
    cosines = (clipped @ ref) / (cl_norms * ref_norm)

    trust = torch.clamp(cosines, min=0.0) ** cosine_power
    if float(trust.sum().item()) < 1e-6:
        return ref, clip_r, trust

    size_t = torch.sqrt(torch.tensor(sizes, dtype=clipped.dtype, device=clipped.device).clamp(min=1.0))
    weights = size_t * trust
    weights = weights / weights.sum().clamp(min=1e-8)
    weighted_avg = (clipped * weights.unsqueeze(1)).sum(dim=0)

    if M >= 5 and trim_beta > 0.0:
        pos_mask = trust > 1e-4
        sub = clipped[pos_mask] if int(pos_mask.sum().item()) >= 3 else clipped
        k_trim = max(0, int(math.floor(trim_beta * sub.size(0))))
        if k_trim > 0 and sub.size(0) - 2 * k_trim >= 1:
            sorted_sub, _ = torch.sort(sub, dim=0)
            trimmed = sorted_sub[k_trim : sub.size(0) - k_trim].mean(dim=0)
        else:
            trimmed = sub.mean(dim=0)
        agg = 0.75 * weighted_avg + 0.25 * trimmed
    else:
        agg = weighted_avg
    return agg, clip_r, trust


def run_federated_experiment(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    partitions: List[np.ndarray],
    model_name: str = "ft_grn",
    algorithm: str = "fedguard",
    local_opt: str = "sgd",
    rounds: int = 100,
    local_epochs: int = 2,
    batch_size: int = 64,
    lr: float = 0.01,
    participation_rate: float = 0.5,
    prox_mu: float = 0.05,
    focal_tau: float = 0.55,
    focal_gamma: float = 1.5,
    absent_scale: float = 0.4,
    grad_clip: float = 1.0,
    server_momentum: float = 0.5,
    malicious_frac: float = 0.0,
    attack_type: str = "none",
    dp_epsilon: Optional[float] = None,
    dp_delta: float = 1e-4,
    dp_clip: float = 1.5,
    use_control_variates: bool = True,
    use_cosine_lr: bool = True,
    seed: int = 42,
    log_curve_every: int = 5,
    return_model: bool = False,
) -> Dict:
    """Run one complete federated training & evaluation simulation."""
    set_seed(seed)
    t_start = time.perf_counter()

    num_clients = len(partitions)
    m_select = max(1, int(round(num_clients * participation_rate)))
    rng = np.random.default_rng(seed)

    # Choose malicious client IDs deterministically
    n_mal = int(round(num_clients * malicious_frac)) if (malicious_frac > 0 and attack_type != "none") else 0
    mal_clients = set(rng.choice(num_clients, size=n_mal, replace=False).tolist()) if n_mal > 0 else set()

    # Pre-build tensors once for ultra-fast CPU batching
    X_tr_t = torch.from_numpy(X_train).float()
    y_tr_t = torch.from_numpy(y_train).long()
    X_te_t = torch.from_numpy(X_test).float()

    # Prepare client datasets (applying label-flipping attack only to malicious clients' local labels)
    client_data = []
    global_counts = torch.bincount(y_tr_t, minlength=2).float()
    global_prior = (global_counts / global_counts.sum().clamp(min=1.0)).clamp(min=1e-4)

    for cid, idx in enumerate(partitions):
        cx = X_tr_t[idx]
        cy = y_tr_t[idx].clone()
        if cid in mal_clients and attack_type == "label_flip":
            cy = 1 - cy
        counts = torch.bincount(cy, minlength=2).float()
        client_data.append((cx, cy, counts))

    in_dim = X_train.shape[1]
    global_model = build_model(model_name, in_dim)
    n_params = count_parameters(global_model)
    param_kb = model_size_kb(global_model)
    w_global = get_flat_params(global_model)

    # Local worker model reused to avoid repeated allocation overhead
    local_model = build_model(model_name, in_dim)

    # Control variates for FedLA-Prox / FedGuard (lightweight SCAFFOLD)
    algo = algorithm.lower()
    use_la_prox = algo in ("fedla_prox", "fedguard", "coord_median_laprox")
    use_cv = use_la_prox and use_control_variates
    c_global = torch.zeros_like(w_global) if use_cv else None
    c_locals = [torch.zeros_like(w_global) for _ in range(num_clients)] if use_cv else None
    server_buf = torch.zeros_like(w_global)

    # DP noise calibration
    sigma = 0.0
    if dp_epsilon is not None and not math.isinf(dp_epsilon):
        sigma = calibrate_sigma_for_epsilon(
            target_epsilon=dp_epsilon,
            sample_rate=participation_rate,
            steps=rounds,
            delta=dp_delta,
        )

    # Choose base local optimizer LR for FedLA-Prox vs baseline
    base_lr = lr
    total_comm_kb = 0.0

    round_steps = []
    round_acc = []
    round_fraud_f1 = []
    round_pr_auc = []
    round_loss = []

    for r in range(1, rounds + 1):
        # Cosine LR decay for FedLA-Prox / FedGuard
        if use_la_prox and use_cosine_lr:
            progress = (r - 1) / max(1, rounds - 1)
            curr_lr = base_lr * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        else:
            curr_lr = base_lr

        if participation_rate >= 1.0 - 1e-9:
            selected = list(range(num_clients))
        else:
            selected = rng.choice(num_clients, size=m_select, replace=False).tolist()

        deltas = []
        sizes = []
        active_cids = []
        round_losses = []
        cv_updates = []

        for cid in selected:
            cx, cy, counts = client_data[cid]
            n_k = cx.size(0)
            if n_k == 0:
                continue

            set_flat_params(local_model, w_global)
            local_model.train()

            # Build loss criterion
            if use_la_prox:
                criterion = LogitAdjustedFocalLoss(
                    class_counts=counts,
                    tau=focal_tau,
                    gamma=focal_gamma,
                    smooth_beta=2.0,
                    global_prior=global_prior,
                    absent_scale=absent_scale,
                )
            else:
                criterion = nn.CrossEntropyLoss()

            # Build optimizer
            if use_la_prox:
                opt = torch.optim.SGD(local_model.parameters(), lr=curr_lr, momentum=0.0, weight_decay=1e-4)
            else:
                opt_name = local_opt.lower()
                if opt_name == "sgd":
                    opt = torch.optim.SGD(local_model.parameters(), lr=curr_lr)
                elif opt_name == "adam":
                    opt = torch.optim.Adam(local_model.parameters(), lr=curr_lr)
                elif opt_name == "adagrad":
                    opt = torch.optim.Adagrad(local_model.parameters(), lr=curr_lr)
                else:
                    raise ValueError(f"Unknown local_opt: {local_opt}")

            # Local epochs
            n_steps = 0
            ep_loss_sum = 0.0
            for _ in range(local_epochs):
                perm = torch.randperm(n_k)
                for s_i in range(0, n_k, batch_size):
                    b_idx = perm[s_i : s_i + batch_size]
                    bx, by = cx[b_idx], cy[b_idx]
                    opt.zero_grad(set_to_none=True)
                    logits = local_model(bx)
                    loss = criterion(logits, by)

                    # Proximal anchor for FedProx / FedLA-Prox / FedGuard
                    if (algo in ("fedprox", "fedla_prox", "fedguard", "coord_median_laprox")) and prox_mu > 0:
                        w_curr = torch.cat([p.reshape(-1) for p in local_model.parameters()])
                        loss = loss + 0.5 * prox_mu * ((w_curr - w_global) ** 2).sum()

                    loss.backward()

                    # Control variate gradient correction (lightweight SCAFFOLD)
                    if use_cv:
                        offset = 0
                        corr = c_global - c_locals[cid]
                        for p in local_model.parameters():
                            if p.grad is not None:
                                numel = p.numel()
                                p.grad.add_(corr[offset : offset + numel].view_as(p), alpha=0.5)
                                offset += numel

                    # Gradient clipping eliminates TabTF/Non-IID loss explosions
                    if use_la_prox or algo == "fedprox":
                        nn.utils.clip_grad_norm_(local_model.parameters(), max_norm=grad_clip)

                    opt.step()
                    ep_loss_sum += float(loss.item())
                    n_steps += 1

            round_losses.append(ep_loss_sum / max(1, n_steps))
            w_local = get_flat_params(local_model)
            delta = w_local - w_global

            # Apply model-poisoning attacks on malicious client delta BEFORE CV computation & upload
            if cid in mal_clients:
                if attack_type == "sign_flip":
                    delta = -3.0 * delta
                elif attack_type == "gaussian_poison":
                    d_norm = max(0.05, float(delta.norm().item()))
                    delta = torch.randn_like(delta) * (d_norm * 2.5 / math.sqrt(n_params))

            # Update control variates from the uploaded delta (zero oracle knowledge)
            if use_cv:
                denom = max(1e-4, n_steps * curr_lr)
                c_new = c_locals[cid] - c_global - delta / denom
                # Gentle clipping keeps control variates numerically bounded
                c_norm = c_new.norm()
                if c_norm > 5.0:
                    c_new = c_new * (5.0 / c_norm)
                cv_updates.append((cid, c_new - c_locals[cid], c_new))

            deltas.append(delta)
            sizes.append(n_k)
            active_cids.append(cid)

            # Communication: server -> client (download) + client -> server (upload)
            total_comm_kb += 2.0 * param_kb

        if not deltas:
            continue

        # --- Server Aggregation ---
        trust_map: Dict[int, float] = {}
        if sigma > 0.0:
            # Strict textbook DP-FedAvg: clip every delta to L2 <= dp_clip and average uniformly (1/M)
            # so aggregate L2 sensitivity is EXACTLY dp_clip / M for Poisson-subsampled Gaussian RDP.
            stack = torch.stack(deltas, dim=0)
            norms = stack.norm(dim=1).clamp(min=1e-8)
            clipped = stack * torch.clamp(dp_clip / norms, max=1.0).unsqueeze(1)
            agg_delta = clipped.mean(dim=0)
            used_clip = dp_clip
        elif algo == "fedguard":
            agg_delta, used_clip, trust = _aggregate_trust_trim(
                deltas,
                sizes,
                cosine_power=1.0,
                norm_clip_mult=2.0,
                trim_beta=0.1,
                dp_clip=None,
            )
            trust_map = {cid: float(trust[i].item()) for i, cid in enumerate(active_cids)}
        elif algo in ("coord_median", "coord_median_laprox"):
            stack = torch.stack(deltas, dim=0)
            agg_delta = torch.median(stack, dim=0).values
            used_clip = dp_clip
        else:
            # Vanilla weighted FedAvg
            total_sz = float(sum(sizes))
            agg_delta = torch.zeros_like(w_global)
            for d, sz in zip(deltas, sizes):
                agg_delta.add_(d, alpha=sz / total_sz)
            used_clip = dp_clip

        # Optional DP Gaussian noise injection (exact sensitivity = used_clip / M)
        if sigma > 0.0:
            noise_std = sigma * used_clip / float(len(deltas))
            agg_delta = agg_delta + torch.randn_like(agg_delta) * noise_std

        # Server-side momentum (FedAvgM) for FedLA-Prox / FedGuard
        if use_la_prox and server_momentum > 0.0:
            server_buf = server_momentum * server_buf + agg_delta
            w_global = w_global + server_buf
        else:
            w_global = w_global + agg_delta

        # Safety clamp against baseline divergence (e.g., TabTF-Adam exploding NaNs)
        if not torch.isfinite(w_global).all():
            w_global = torch.nan_to_num(w_global, nan=0.0, posinf=5.0, neginf=-5.0)

        # Update server control variate cleanly (zero oracle knowledge; disabled under finite DP)
        if use_cv and cv_updates and sigma == 0.0:
            avg_dc = torch.zeros_like(c_global)
            for cid, dc, c_new in cv_updates:
                c_locals[cid] = c_new
                avg_dc.add_(dc, alpha=1.0 / num_clients)
            c_global = c_global + 0.5 * avg_dc

        if r == 1 or r % log_curve_every == 0 or r == rounds:
            set_flat_params(global_model, w_global)
            probs = predict_proba(global_model, X_te_t)
            m = evaluate_predictions(y_test, probs)
            round_steps.append(r)
            round_acc.append(m["accuracy"])
            round_fraud_f1.append(m["fraud_f1"])
            round_pr_auc.append(m["pr_auc"])
            round_loss.append(float(np.mean(round_losses)))

    set_flat_params(global_model, w_global)
    final_probs = predict_proba(global_model, X_te_t)
    final_metrics = evaluate_predictions(y_test, final_probs)

    train_time = float(time.perf_counter() - t_start)
    final_metrics.update(
        {
            "train_time_sec": train_time,
            "comm_mb_total": float(total_comm_kb / 1024.0),
            "params": int(n_params),
            "model_kb": float(param_kb),
            "dp_sigma": float(sigma),
            "dp_epsilon": float(dp_epsilon) if dp_epsilon is not None else float("inf"),
            "curves": {
                "rounds": round_steps,
                "accuracy": round_acc,
                "fraud_f1": round_fraud_f1,
                "pr_auc": round_pr_auc,
                "loss": round_loss,
            },
        }
    )
    if return_model:
        return final_metrics, global_model, final_probs
    return final_metrics

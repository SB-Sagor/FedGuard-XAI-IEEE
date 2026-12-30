"""FedXAI-Consensus: Privacy-Preserving Federated XAI + Quantitative Faithfulness Suite."""
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge


def compute_intrinsic_gfa(model: torch.nn.Module, X: np.ndarray) -> np.ndarray:
    """Mean intrinsic Gated Feature Attention weights per feature."""
    model.eval()
    with torch.no_grad():
        xt = torch.from_numpy(X).float()
        _, gates = model(xt, return_gates=True)
    return gates.mean(dim=0).cpu().numpy()


def compute_integrated_gradients(
    model: torch.nn.Module,
    X: np.ndarray,
    baseline: np.ndarray,
    steps: int = 20,
    target_class: int = 1,
) -> np.ndarray:
    """Local Integrated Gradients attribution magnitude (batch-vectorized)."""
    model.eval()
    xt = torch.from_numpy(X).float()
    bt = torch.from_numpy(baseline).float().unsqueeze(0).expand_as(xt)
    diff = xt - bt

    total_grads = torch.zeros_like(xt)
    for alpha in np.linspace(0.0, 1.0, steps + 1)[1:]:
        inp = (bt + float(alpha) * diff).detach().requires_grad_(True)
        logits = model(inp)
        probs = F.softmax(logits, dim=-1)[:, target_class]
        grad = torch.autograd.grad(probs.sum(), inp)[0]
        total_grads += grad.detach()

    avg_grads = total_grads / float(steps)
    ig = (diff * avg_grads).numpy()
    return ig


def compute_fedxai_consensus(
    model: torch.nn.Module,
    X_train: np.ndarray,
    partitions: List[np.ndarray],
    baseline: np.ndarray,
    max_per_client: int = 25,
    seed: int = 42,
    dp_noise_scale: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute privacy-preserving federated global feature attributions.

    Each client computes local attributions (Intrinsic GFA + |Integrated Gradients|)
    strictly on its own private local data and sends ONLY the aggregated 1D feature
    attribution summary (optionally perturbed with Gaussian DP noise) to the server.
    Raw client samples NEVER leave client devices.

    Returns:
      consensus: normalized consensus importance vector (F,)
      gfa_global: normalized mean GFA importance vector (F,)
      ig_global: normalized mean |IG| importance vector (F,)
    """
    rng = np.random.default_rng(seed)
    n_features = X_train.shape[1]
    gfa_sum = np.zeros(n_features, dtype=np.float64)
    ig_sum = np.zeros(n_features, dtype=np.float64)
    total_w = 0.0

    for idx in partitions:
        if len(idx) == 0:
            continue
        take = idx if len(idx) <= max_per_client else rng.choice(idx, size=max_per_client, replace=False)
        cx = X_train[take]
        w = float(len(idx))

        gfa_loc = compute_intrinsic_gfa(model, cx)
        ig_loc = np.mean(np.abs(compute_integrated_gradients(model, cx, baseline, steps=16)), axis=0)

        # Normalize per client to bound sensitivity before aggregation
        gfa_loc = gfa_loc / (gfa_loc.sum() + 1e-8)
        ig_loc = ig_loc / (ig_loc.sum() + 1e-8)

        if dp_noise_scale > 0.0:
            gfa_loc = np.clip(gfa_loc + rng.normal(0.0, dp_noise_scale, size=n_features), 0.0, None)
            ig_loc = np.clip(ig_loc + rng.normal(0.0, dp_noise_scale, size=n_features), 0.0, None)

        gfa_sum += w * gfa_loc
        ig_sum += w * ig_loc
        total_w += w

    gfa_global = gfa_sum / max(1e-8, total_w)
    ig_global = ig_sum / max(1e-8, total_w)
    gfa_global = gfa_global / (gfa_global.sum() + 1e-8)
    ig_global = ig_global / (ig_global.sum() + 1e-8)

    # Consensus blends intrinsic GFA (structural reliance) & IG (marginal sensitivity)
    consensus = 0.45 * gfa_global + 0.55 * ig_global
    consensus = consensus / (consensus.sum() + 1e-8)
    return consensus, gfa_global, ig_global


def compute_rf_gini_baseline(X_train: np.ndarray, y_train: np.ndarray, seed: int = 42) -> np.ndarray:
    """Reproduces Hasan et al. Fig. 5(a) centralized Random Forest Gini importance."""
    rf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
    rf.fit(X_train, y_train)
    imp = rf.feature_importances_.astype(np.float64)
    return imp / (imp.sum() + 1e-8)


def evaluate_faithfulness(
    model: torch.nn.Module,
    X_eval: np.ndarray,
    importance: np.ndarray,
    baseline: np.ndarray,
    top_k: int = 5,
    max_samples: int = 400,
    seed: int = 42,
) -> Dict:
    """Quantitative XAI faithfulness metrics on high-confidence test samples.

    - Deletion AUC: mask top-k features to baseline progressively; LOWER = more faithful.
    - Insertion AUC: start from baseline and reveal top-k features; HIGHER = more faithful.
    - Comprehensiveness (top_k): P(orig) - P(top_k deleted); HIGHER = more faithful.
    - Sufficiency (top_k): P(orig) - P(only top_k kept); LOWER = more faithful.
    """
    model.eval()
    rng = np.random.default_rng(seed)
    idx = np.arange(len(X_eval))
    if len(idx) > max_samples:
        idx = rng.choice(idx, size=max_samples, replace=False)
    Xs = X_eval[idx].copy()

    order = np.argsort(-np.abs(importance))
    n_f = Xs.shape[1]

    with torch.no_grad():
        base_probs = F.softmax(model(torch.from_numpy(Xs).float()), dim=-1)[:, 1].numpy()

    # Focus faithfulness on predicted-positive / active fraud decision cases (if enough exist)
    # Using class-specific probability of each instance's predicted class for symmetric evaluation
    pred_cls = (base_probs >= 0.5).astype(np.int64)

    def _pred_conf(X_arr: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            p_all = F.softmax(model(torch.from_numpy(X_arr).float()), dim=-1).numpy()
        return p_all[np.arange(len(X_arr)), pred_cls]

    orig_conf = _pred_conf(Xs)
    base_tile = np.tile(baseline, (len(Xs), 1))

    # Progressive deletion & insertion curves
    del_curve = [float(orig_conf.mean())]
    ins_curve = [float(_pred_conf(base_tile).mean())]

    X_del = Xs.copy()
    X_ins = base_tile.copy()
    for step in range(n_f):
        f_idx = order[step]
        X_del[:, f_idx] = baseline[f_idx]
        X_ins[:, f_idx] = Xs[:, f_idx]
        del_curve.append(float(_pred_conf(X_del).mean()))
        ins_curve.append(float(_pred_conf(X_ins).mean()))

    xs_axis = np.linspace(0.0, 1.0, n_f + 1)
    del_auc = float(np.trapezoid(del_curve, xs_axis))
    ins_auc = float(np.trapezoid(ins_curve, xs_axis))

    k_eff = min(top_k, n_f)
    comprehensiveness = float(orig_conf.mean() - del_curve[k_eff])
    sufficiency = float(orig_conf.mean() - ins_curve[k_eff])

    return {
        "deletion_auc": del_auc,
        "insertion_auc": ins_auc,
        "comprehensiveness_top5": comprehensiveness,
        "sufficiency_top5": sufficiency,
        "deletion_curve": del_curve,
        "insertion_curve": ins_curve,
        "curve_fractions": xs_axis.tolist(),
    }


def compute_rank_stability(importance_dict: Dict[str, np.ndarray], top_k: int = 5) -> Dict:
    """Pairwise Spearman rho and Top-k Jaccard similarity across alpha regimes."""
    keys = list(importance_dict.keys())
    rhos, jaccards = [], []
    pairs = {}
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            k1, k2 = keys[i], keys[j]
            v1, v2 = importance_dict[k1], importance_dict[k2]
            rho = float(spearmanr(v1, v2).statistic)
            t1 = set(np.argsort(-v1)[:top_k].tolist())
            t2 = set(np.argsort(-v2)[:top_k].tolist())
            jac = float(len(t1 & t2) / max(1, len(t1 | t2)))
            pairs[f"{k1}_vs_{k2}"] = {"spearman_rho": rho, "top5_jaccard": jac}
            rhos.append(rho)
            jaccards.append(jac)
    return {
        "mean_spearman_rho": float(np.mean(rhos)) if rhos else 1.0,
        "mean_top5_jaccard": float(np.mean(jaccards)) if jaccards else 1.0,
        "pairs": pairs,
    }


def local_lime_explanation(
    model: torch.nn.Module,
    x_instance: np.ndarray,
    X_ref: np.ndarray,
    num_samples: int = 1000,
    kernel_width: float | None = None,
    seed: int = 42,
) -> Tuple[np.ndarray, float]:
    """Exact Hasan et al. Eq. (6) weighted local linear surrogate (LIME)."""
    rng = np.random.default_rng(seed)
    n_f = x_instance.shape[0]
    stds = np.std(X_ref, axis=0)
    stds = np.where(stds < 1e-4, 0.5, stds)

    Z = x_instance + rng.normal(0.0, 1.0, size=(num_samples, n_f)) * stds * 0.75
    Z[0] = x_instance

    model.eval()
    with torch.no_grad():
        fz = F.softmax(model(torch.from_numpy(Z).float()), dim=-1)[:, 1].numpy()

    dists = np.linalg.norm((Z - x_instance) / stds, axis=1)
    if kernel_width is None:
        kernel_width = 0.75 * np.sqrt(n_f)
    weights = np.exp(-(dists ** 2) / (2.0 * kernel_width ** 2))

    # Local attribution coefficient * (normalized feature deviation from reference mean)
    surrogate = Ridge(alpha=1.0)
    surrogate.fit(Z, fz, sample_weight=weights)
    contrib = surrogate.coef_ * (x_instance - X_ref.mean(axis=0))
    return contrib, float(fz[0])


def local_shapley_mc(
    model: torch.nn.Module,
    x_instance: np.ndarray,
    baseline: np.ndarray,
    n_permutations: int = 120,
    seed: int = 42,
) -> Tuple[np.ndarray, float]:
    """Monte Carlo approximation to exact cooperative game-theoretic Shapley values (Eq. 5)."""
    rng = np.random.default_rng(seed)
    n_f = x_instance.shape[0]
    shap_vals = np.zeros(n_f, dtype=np.float64)

    batch_samples = []
    meta = []
    for _ in range(n_permutations):
        perm = rng.permutation(n_f)
        curr = baseline.copy()
        batch_samples.append(curr.copy())
        for f_idx in perm:
            curr = curr.copy()
            curr[f_idx] = x_instance[f_idx]
            batch_samples.append(curr)
        meta.append(perm)

    arr = np.asarray(batch_samples, dtype=np.float32)
    model.eval()
    with torch.no_grad():
        probs = F.softmax(model(torch.from_numpy(arr)), dim=-1)[:, 1].numpy()

    stride = n_f + 1
    for p_i, perm in enumerate(meta):
        seq = probs[p_i * stride : (p_i + 1) * stride]
        diffs = seq[1:] - seq[:-1]
        for k, f_idx in enumerate(perm):
            shap_vals[f_idx] += diffs[k]

    shap_vals /= float(n_permutations)
    with torch.no_grad():
        p_inst = float(F.softmax(model(torch.from_numpy(x_instance[None]).float()), dim=-1)[0, 1].item())
    return shap_vals, p_inst

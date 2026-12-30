"""Recalibrate Exp 5 DP clipping bound using empirical median client update norm."""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

torch.set_num_threads(1)

from data.preprocessing import load_ethereum_data
from data.partitioning import partition_dirichlet
from federated.algorithms import (
    build_model,
    get_flat_params,
    run_federated_experiment,
    set_flat_params,
    set_seed,
)
from federated.losses import LogitAdjustedFocalLoss

OUT_DIR = ROOT / "outputs"
JSON_PATH = OUT_DIR / "all_results.json"


def measure_empirical_delta_norm(rounds: int = 5, seed: int = 42) -> float:
    """Quick non-DP pass on alpha=0.1 to measure median honest client update L2 norm."""
    set_seed(seed)
    X_tr, y_tr, _, _, _ = load_ethereum_data("fedguard_20", seed=seed)
    parts = partition_dirichlet(y_tr, num_clients=20, alpha=0.1, min_samples=12, seed=seed)
    X_t = torch.from_numpy(X_tr).float()
    y_t = torch.from_numpy(y_tr).long()
    g_counts = torch.bincount(y_t, minlength=2).float()
    g_prior = (g_counts / g_counts.sum().clamp(min=1.0)).clamp(min=1e-4)

    g_model = build_model("ft_grn", X_tr.shape[1])
    l_model = build_model("ft_grn", X_tr.shape[1])
    w_global = get_flat_params(g_model)

    norms = []
    for _ in range(rounds):
        deltas = []
        for idx in parts:
            cx, cy = X_t[idx], y_t[idx]
            counts = torch.bincount(cy, minlength=2).float()
            set_flat_params(l_model, w_global)
            l_model.train()
            crit = LogitAdjustedFocalLoss(counts, tau=0.55, gamma=1.5, smooth_beta=2.0, global_prior=g_prior, absent_scale=0.55)
            opt = torch.optim.SGD(l_model.parameters(), lr=0.05, weight_decay=1e-4)
            for _ in range(2):
                perm = torch.randperm(cx.size(0))
                for s in range(0, cx.size(0), 64):
                    b = perm[s : s + 64]
                    opt.zero_grad(set_to_none=True)
                    loss = crit(l_model(cx[b]), cy[b])
                    w_curr = torch.cat([p.reshape(-1) for p in l_model.parameters()])
                    loss = loss + 0.5 * 0.02 * ((w_curr - w_global) ** 2).sum()
                    loss.backward()
                    nn.utils.clip_grad_norm_(l_model.parameters(), max_norm=1.0)
                    opt.step()
            d = get_flat_params(l_model) - w_global
            norms.append(float(d.norm().item()))
            deltas.append(d)
        w_global = w_global + torch.stack(deltas, dim=0).mean(dim=0)

    med_norm = float(np.median(norms))
    p25, p75 = float(np.percentile(norms, 25)), float(np.percentile(norms, 75))
    print(f"Empirical client delta L2 norm (alpha=0.1, {rounds} rounds): median={med_norm:.4f} (IQR: {p25:.4f}–{p75:.4f})")
    # Choose dp_clip tightly anchored to empirical norm (clamped cleanly to [0.06, 0.20])
    chosen = round(float(np.clip(med_norm, 0.06, 0.20)), 3)
    print(f"Selected calibrated dp_clip = {chosen}")
    return chosen


def _dp_worker(args):
    eps, sd, dp_clip, rounds = args
    torch.set_num_threads(1)
    X_tr, y_tr, X_te, y_te, _ = load_ethereum_data("fedguard_20", seed=sd)
    parts = partition_dirichlet(y_tr, num_clients=20, alpha=0.1, min_samples=12, seed=sd)
    res = run_federated_experiment(
        X_tr, y_tr, X_te, y_te, parts,
        model_name="ft_grn", algorithm="fedguard", rounds=rounds, lr=0.05,
        participation_rate=1.0, prox_mu=0.02, focal_tau=0.55, absent_scale=0.55,
        dp_epsilon=None if np.isinf(eps) else eps, dp_delta=1e-4, dp_clip=dp_clip,
        seed=sd, log_curve_every=10,
    )
    ek = "inf" if np.isinf(eps) else f"{eps:.0f}"
    return ek, res


def main():
    t0 = time.perf_counter()
    dp_clip = measure_empirical_delta_norm(rounds=5, seed=42)
    rounds = 50
    eps_list = [float("inf"), 10.0, 5.0, 2.0, 1.0]
    seeds = [42, 101, 202]
    jobs = [(eps, sd, dp_clip, rounds) for eps in eps_list for sd in seeds]

    grouped = {}
    with ProcessPoolExecutor(max_workers=7) as pool:
        for ek, res in pool.map(_dp_worker, jobs):
            grouped.setdefault(ek, []).append(res)

    keys = [
        "accuracy", "fraud_precision", "fraud_recall", "fraud_f1",
        "weighted_precision", "weighted_recall", "weighted_f1",
        "roc_auc", "pr_auc", "mcc", "fpr_at_95_tpr",
        "train_time_sec", "comm_mb_total",
    ]
    exp5_new = {}
    rows = []
    print(f"\n=== Recalibrated Exp 5 DP Trade-off (dp_clip={dp_clip}, C=1.0, rounds={rounds}, delta=1e-4) ===")
    for eps in eps_list:
        ek = "inf" if np.isinf(eps) else f"{eps:.0f}"
        runs = grouped[ek]
        summary = {
            "params": runs[0]["params"],
            "model_kb": runs[0]["model_kb"],
            "n_seeds": len(runs),
            "dp_sigma": float(runs[0]["dp_sigma"]),
            "dp_clip": float(dp_clip),
            "participation_rate": 1.0,
            "rounds": rounds,
        }
        for k in keys:
            vals = np.array([r[k] for r in runs], dtype=np.float64)
            summary[f"{k}_mean"] = float(np.mean(vals))
            summary[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            summary[f"{k}_values"] = [float(v) for v in vals]
        exp5_new[ek] = summary
        print(
            f"  eps={ek:3s} (sigma={summary['dp_sigma']:.3f}, clip={dp_clip:.3f}) | "
            f"Acc={summary['accuracy_mean']:.4f} F-F1={summary['fraud_f1_mean']:.4f}±{summary['fraud_f1_std']:.3f} "
            f"PR={summary['pr_auc_mean']:.4f} MCC={summary['mcc_mean']:.4f}"
        )
        rows.append({
            "epsilon": ek, "sigma": summary["dp_sigma"], "dp_clip": dp_clip,
            "acc_mean": summary["accuracy_mean"], "fraud_f1_mean": summary["fraud_f1_mean"],
            "fraud_f1_std": summary["fraud_f1_std"], "pr_auc_mean": summary["pr_auc_mean"],
            "mcc_mean": summary["mcc_mean"],
        })

    # Update ONLY exp5_dp_tradeoff inside all_results.json
    with open(JSON_PATH) as f:
        data = json.load(f)
    data["exp5_dp_tradeoff"] = exp5_new
    with open(JSON_PATH, "w") as f:
        json.dump(data, f, indent=2)
    pd.DataFrame(rows).to_csv(OUT_DIR / "table_exp5_dp_tradeoff.csv", index=False)
    print(f"Updated exp5_dp_tradeoff in {JSON_PATH} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()

"""Re-verify Exp 4 (100% attack-blind stateless Byzantine) and Exp 5 (strict 1/M stateless DP-FedAvg)
plus Exp 1 Colab parity sanity check (kaggle_a01, seed=42).

Updates outputs/table_exp4_byzantine.csv, outputs/table_exp5_dp_tradeoff.csv,
outputs/all_results.json, and the 4 FT-GRN Byzantine entries in outputs/confusion_matrices.json.
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

torch.set_num_threads(1)

from data.preprocessing import load_ethereum_data
from data.partitioning import partition_dirichlet
from federated.algorithms import evaluate_predictions, run_federated_experiment

OUT_DIR = ROOT / "outputs"
ALL_JSON = OUT_DIR / "all_results.json"
CM_JSON = OUT_DIR / "confusion_matrices.json"
SEEDS_3 = [42, 101, 202]
DP_CLIP = 0.07


def _agg_runs(runs):
    keys = [
        "accuracy", "fraud_precision", "fraud_recall", "fraud_f1",
        "weighted_precision", "weighted_recall", "weighted_f1",
        "roc_auc", "pr_auc", "mcc", "fpr_at_95_tpr",
        "train_time_sec", "comm_mb_total",
    ]
    out = {}
    for k in keys:
        vals = [float(r[k]) for r in runs]
        out[f"{k}_mean"] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        out[f"{k}_values"] = vals
    return out


def _exp4_worker(args):
    method_label, algo, atk, mf, sd = args
    torch.set_num_threads(1)
    X_tr, y_tr, X_te, y_te, _ = load_ethereum_data("fedguard_20", seed=sd)
    parts = partition_dirichlet(y_tr, num_clients=20, alpha=0.1, min_samples=12, seed=sd)
    res, _, probs = run_federated_experiment(
        X_tr, y_tr, X_te, y_te, parts,
        model_name="ft_grn", algorithm=algo, local_opt="sgd",
        rounds=80, lr=0.05, participation_rate=1.0,
        prox_mu=0.02, focal_tau=0.55, absent_scale=0.55,
        malicious_frac=mf, attack_type=atk,
        use_control_variates=False, seed=sd,
        log_curve_every=20, return_model=True,
    )
    cm_dict = None
    if sd == 42 and mf == 0.3:
        y_pred = (probs >= 0.5).astype(np.int64)
        tn, fp, fn, tp = confusion_matrix(y_te, y_pred, labels=[0, 1]).ravel()
        ev = evaluate_predictions(y_te, probs)
        cm_dict = {
            "label": method_label,
            "dataset": "ethereum",
            "regime": "dir_0.1",
            "test_total": int(len(y_te)),
            "actual_normal": int((y_te == 0).sum()),
            "actual_fraud": int((y_te == 1).sum()),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "accuracy": ev["accuracy"],
            "fraud_precision": ev["fraud_precision"],
            "fraud_recall": ev["fraud_recall"],
            "fraud_f1": ev["fraud_f1"],
            "weighted_f1": ev["weighted_f1"],
            "pr_auc": ev["pr_auc"],
            "roc_auc": ev["roc_auc"],
            "mcc": ev["mcc"],
            "fpr": float(fp / max(1, fp + tn)),
            "fnr": float(fn / max(1, fn + tp)),
            "train_time_sec": res["train_time_sec"],
            "params": res["params"],
        }
    return (atk, f"{int(mf * 100)}%", method_label, sd), res, cm_dict


def _exp5_worker(args):
    eps, sd = args
    torch.set_num_threads(1)
    X_tr, y_tr, X_te, y_te, _ = load_ethereum_data("fedguard_20", seed=sd)
    parts = partition_dirichlet(y_tr, num_clients=20, alpha=0.1, min_samples=12, seed=sd)
    res = run_federated_experiment(
        X_tr, y_tr, X_te, y_te, parts,
        model_name="ft_grn", algorithm="fedguard", rounds=50, lr=0.05,
        participation_rate=1.0, prox_mu=0.02, focal_tau=0.55, absent_scale=0.55,
        dp_epsilon=None if np.isinf(eps) else eps, dp_delta=1e-4, dp_clip=DP_CLIP,
        use_control_variates=False, seed=sd, log_curve_every=10,
    )
    ek = "inf" if np.isinf(eps) else f"{eps:.0f}"
    return (ek, sd), res


def main():
    t0 = time.perf_counter()

    # 1. Sanity check Exp 1 kaggle_a01 seed=42 (must match Colab TN=1476, FP=57, FN=15, TP=421)
    X_tr, y_tr, X_te, y_te, _ = load_ethereum_data("fedguard_20", seed=42)
    parts = partition_dirichlet(y_tr, num_clients=20, alpha=0.1, min_samples=12, seed=42)
    res_s, _, probs_s = run_federated_experiment(
        X_tr, y_tr, X_te, y_te, parts,
        model_name="ft_grn", algorithm="fedguard", local_opt="sgd",
        rounds=100, lr=0.05, participation_rate=0.5,
        prox_mu=0.02, focal_tau=0.55, absent_scale=0.55,
        use_control_variates=True, seed=42, log_curve_every=50, return_model=True,
    )
    tn, fp, fn, tp = confusion_matrix(y_te, (probs_s >= 0.5).astype(np.int64), labels=[0, 1]).ravel()
    print(f"=== EXP 1 COLAB PARITY CHECK (kaggle_a01, seed=42) ===")
    print(f"  TN={tn} FP={fp} FN={fn} TP={tp} | F1={res_s['fraud_f1']:.4f} | Expected: 1476/57/15/421 (F1=0.9212)")
    assert (tn, fp, fn, tp) == (1476, 57, 15, 421), f"PARITY MISMATCH: {(tn, fp, fn, tp)}"
    print("  [EXACT MATCH CONFIRMED!]")

    all_res = json.loads(ALL_JSON.read_text(encoding="utf-8"))

    # 2. Exp 4: 100%-blind stateless Byzantine (NoCV)
    atks = ["sign_flip", "label_flip"]
    mfs = [0.0, 0.1, 0.2, 0.3]
    methods = [
        ("FT-GRN-CoordMedian", "coord_median_laprox"),
        ("FedGuard-TrustTrim", "fedguard"),
    ]
    jobs4 = [(ml, algo, a, mf, sd) for ml, algo in methods for a in atks for mf in mfs for sd in SEEDS_3]
    g4 = {}
    new_cms = {}
    with ProcessPoolExecutor(max_workers=7) as pool:
        for (atk, mk, ml, _sd), res, cm_dict in pool.map(_exp4_worker, jobs4):
            g4.setdefault((atk, mk, ml), []).append(res)
            if cm_dict is not None:
                new_cms[(f"byz_{atk}_30", ml)] = cm_dict

    print("\n=== EXP 4: 100%-Blind Stateless Byzantine (use_control_variates=False, 3 seeds) ===")
    for atk in atks:
        for mk in ["0%", "10%", "20%", "30%"]:
            for ml, _ in methods:
                agg = _agg_runs(g4[(atk, mk, ml)])
                all_res["exp4_byzantine"][atk][mk][ml] = agg
                print(
                    f"  {atk:10s} {mk:3s} | {ml:18s} | Acc={agg['accuracy_mean']:.4f} "
                    f"F1={agg['fraud_f1_mean']:.4f} PR={agg['pr_auc_mean']:.4f} MCC={agg['mcc_mean']:.4f}"
                )

    df4 = pd.read_csv(OUT_DIR / "table_exp4_byzantine.csv")
    for idx, row in df4.iterrows():
        ml = row["method"]
        if ml in ("FT-GRN-CoordMedian", "FedGuard-TrustTrim"):
            agg = all_res["exp4_byzantine"][row["attack"]][row["malicious_pct"]][ml]
            df4.loc[idx, "acc_mean"] = agg["accuracy_mean"]
            df4.loc[idx, "fraud_f1_mean"] = agg["fraud_f1_mean"]
            df4.loc[idx, "pr_auc_mean"] = agg["pr_auc_mean"]
            df4.loc[idx, "mcc_mean"] = agg["mcc_mean"]
    df4.to_csv(OUT_DIR / "table_exp4_byzantine.csv", index=False)

    cm_all = json.loads(CM_JSON.read_text(encoding="utf-8"))
    for (gk, ml), cm_entry in new_cms.items():
        cm_all["groups"][gk][ml] = cm_entry
        print(f"  CM [{gk}] {ml:18s}: {cm_entry['tn']}/{cm_entry['fp']}/{cm_entry['fn']}/{cm_entry['tp']} (F1={cm_entry['fraud_f1']:.4f})")
    CM_JSON.write_text(json.dumps(cm_all, indent=2), encoding="utf-8")

    # 3. Exp 5: Strict uniform 1/M stateless DP-FedAvg
    eps_list = [float("inf"), 10.0, 5.0, 2.0, 1.0]
    jobs5 = [(eps, sd) for eps in eps_list for sd in SEEDS_3]
    g5 = {}
    with ProcessPoolExecutor(max_workers=7) as pool:
        for (ek, _sd), res in pool.map(_exp5_worker, jobs5):
            g5.setdefault(ek, []).append(res)

    print(f"\n=== EXP 5: Strict Uniform 1/M DP-FedAvg (NoCV, clip={DP_CLIP}, delta=1e-4, 3 seeds) ===")
    exp5_new, rows5 = {}, []
    for eps in eps_list:
        ek = "inf" if np.isinf(eps) else f"{eps:.0f}"
        runs = g5[ek]
        agg = _agg_runs(runs)
        agg["dp_sigma"] = float(runs[0]["dp_sigma"])
        agg["dp_clip"] = DP_CLIP
        exp5_new[ek] = agg
        print(
            f"  eps={ek:3s} (sigma={agg['dp_sigma']:6.3f}) | Acc={agg['accuracy_mean']:.4f} "
            f"F1={agg['fraud_f1_mean']:.4f}±{agg['fraud_f1_std']:.4f} "
            f"PR={agg['pr_auc_mean']:.4f} MCC={agg['mcc_mean']:.4f}"
        )
        rows5.append({
            "epsilon": ek, "sigma": agg["dp_sigma"], "dp_clip": DP_CLIP,
            "acc_mean": agg["accuracy_mean"],
            "fraud_f1_mean": agg["fraud_f1_mean"],
            "fraud_f1_std": agg["fraud_f1_std"],
            "pr_auc_mean": agg["pr_auc_mean"],
            "mcc_mean": agg["mcc_mean"],
        })
    all_res["exp5_dp_tradeoff"] = exp5_new
    pd.DataFrame(rows5).to_csv(OUT_DIR / "table_exp5_dp_tradeoff.csv", index=False)
    ALL_JSON.write_text(json.dumps(all_res, indent=2), encoding="utf-8")

    print(f"\nCompleted parity check + Exp 4 + Exp 5 in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()

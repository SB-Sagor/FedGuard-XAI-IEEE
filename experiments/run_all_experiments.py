"""Parallelized Master Experiment Runner for FedGuard-XAI IEEE Paper (All 7 Suites)."""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from scipy.stats import ttest_rel, wilcoxon

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

torch.set_num_threads(1)

from data.preprocessing import (
    dataset_forensic_stats,
    load_ethereum_data,
    load_fusechain_data,
)
from data.partitioning import (
    describe_partitions,
    partition_dirichlet,
    partition_iid,
)
from federated.algorithms import run_federated_experiment
from xai.fed_xai import (
    compute_fedxai_consensus,
    compute_rank_stability,
    compute_rf_gini_baseline,
    evaluate_faithfulness,
    local_lime_explanation,
    local_shapley_mc,
)

OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
N_WORKERS = min(7, max(1, (os.cpu_count() or 4) - 2))

# Per-worker lightweight cache so each spawned worker loads each CSV/parquet only once
_WORKER_CACHE = {}


def _get_dataset(dataset_name: str, mode: str, seed: int):
    key = (dataset_name, mode, seed)
    if key not in _WORKER_CACHE:
        if dataset_name == "ethereum":
            _WORKER_CACHE[key] = load_ethereum_data(mode, seed=seed)
        else:
            _WORKER_CACHE[key] = load_fusechain_data(seed=seed)
    return _WORKER_CACHE[key]


def _make_partitions(y_tr: np.ndarray, regime: str, num_clients: int, seed: int):
    if regime == "iid":
        return partition_iid(y_tr, num_clients=num_clients, seed=seed)
    alpha = float(regime.split("_")[1])
    return partition_dirichlet(y_tr, num_clients=num_clients, alpha=alpha, min_samples=12, seed=seed)


def _worker_run(job: Dict):
    torch.set_num_threads(1)
    X_tr, y_tr, X_te, y_te, _ = _get_dataset(job["dataset"], job["mode"], job["seed"])
    parts = _make_partitions(y_tr, job["regime"], 20, job["seed"])
    res = run_federated_experiment(
        X_tr, y_tr, X_te, y_te, parts,
        **job["kwargs"],
    )
    return job["key"], res


def _agg_runs(runs: List[Dict]) -> Dict:
    keys = [
        "accuracy", "fraud_precision", "fraud_recall", "fraud_f1",
        "weighted_precision", "weighted_recall", "weighted_f1",
        "roc_auc", "pr_auc", "mcc", "fpr_at_95_tpr",
        "train_time_sec", "comm_mb_total",
    ]
    summary = {
        "params": runs[0]["params"],
        "model_kb": runs[0]["model_kb"],
        "n_seeds": len(runs),
    }
    for k in keys:
        vals = np.array([r[k] for r in runs], dtype=np.float64)
        summary[f"{k}_mean"] = float(np.mean(vals))
        summary[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        summary[f"{k}_values"] = [float(v) for v in vals]

    if "curves" in runs[0]:
        summary["curves"] = {"rounds": runs[0]["curves"]["rounds"]}
        for ck in ("accuracy", "fraud_f1", "pr_auc", "loss"):
            mat = np.array([r["curves"][ck] for r in runs], dtype=np.float64)
            summary["curves"][ck] = np.mean(mat, axis=0).tolist()
            summary["curves"][f"{ck}_std"] = np.std(mat, axis=0).tolist()
    return summary


def _stat_tests(a: List[float], b: List[float]) -> Dict:
    va, vb = np.array(a, dtype=np.float64), np.array(b, dtype=np.float64)
    diff = va - vb
    if np.allclose(diff, 0.0):
        return {"mean_diff": 0.0, "t_pval": 1.0, "wilcoxon_pval": 1.0}
    t_res = ttest_rel(va, vb)
    try:
        w_p = float(wilcoxon(va, vb).pvalue)
    except Exception:
        w_p = float("nan")
    return {
        "mean_diff": float(np.mean(diff)),
        "t_stat": float(t_res.statistic),
        "t_pval": float(t_res.pvalue),
        "wilcoxon_pval": w_p,
    }


def _execute_batch(jobs: List[Dict], pool: ProcessPoolExecutor, desc: str) -> Dict[tuple, List[Dict]]:
    t0 = time.perf_counter()
    grouped: Dict[tuple, List[Dict]] = {}
    for key, res in pool.map(_worker_run, jobs, chunksize=1):
        grouped.setdefault(key, []).append(res)
    print(f"  [DONE] {desc}: {len(jobs)} runs in {time.perf_counter() - t0:.1f}s")
    return grouped


def main():
    t0_all = time.perf_counter()
    print(f"Launching FedGuard-XAI master suite with {N_WORKERS} parallel CPU workers (threads=1 each)...")
    results = {}

    forensic = dataset_forensic_stats()
    results["forensic_stats"] = forensic
    _, y_tr_ref, _, _, _ = load_ethereum_data("fedguard_20", seed=42)
    results["partition_stats"] = {
        reg: describe_partitions(y_tr_ref, _make_partitions(y_tr_ref, reg, 20, 42))
        for reg in ["iid", "dir_1.0", "dir_0.1", "dir_0.01"]
    }

    SEEDS_5 = [42, 101, 202, 303, 404]
    SEEDS_3 = [42, 101, 202]

    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        # =====================================================================
        # EXP 1: Main Benchmark (Kaggle Ethereum)
        # =====================================================================
        print("\n=== [1] Main Benchmark (Kaggle Ethereum) ===")
        regimes = [("iid", 80), ("dir_1.0", 90), ("dir_0.1", 100), ("dir_0.01", 110)]
        methods_exp1 = [
            ("2NN-FedAvg-SGD", "hasan_baseline", "2nn", "fedavg", "sgd", 0.01),
            ("2NN-FedAvg-Adam", "hasan_baseline", "2nn", "fedavg", "adam", 0.01),
            ("TabTF-FedAvg-SGD", "hasan_baseline", "tabtf", "fedavg", "sgd", 0.01),
            ("TabTF-FedAvg-Adam", "hasan_baseline", "tabtf", "fedavg", "adam", 0.01),
            ("2NN-FedProx", "hasan_baseline", "2nn", "fedprox", "sgd", 0.01),
            ("TabTF-FedProx", "hasan_baseline", "tabtf", "fedprox", "sgd", 0.01),
            ("FedGuard-XAI-Exact20", "fedguard_20_exact", "ft_grn", "fedguard", "sgd", 0.05),
            ("FedGuard-XAI", "fedguard_20", "ft_grn", "fedguard", "sgd", 0.05),
        ]
        jobs1 = []
        for reg, rds in regimes:
            for C in (0.5, 1.0):
                ck = f"C={C:.1f}"
                for m_label, mode, m_name, algo, opt, lr in methods_exp1:
                    seeds = SEEDS_3 if (m_name == "tabtf") else SEEDS_5
                    for sd in seeds:
                        jobs1.append({
                            "key": (reg, ck, m_label),
                            "dataset": "ethereum", "mode": mode, "regime": reg, "seed": sd,
                            "kwargs": dict(
                                model_name=m_name, algorithm=algo, local_opt=opt,
                                rounds=rds, lr=lr, participation_rate=C,
                                prox_mu=0.02 if algo == "fedguard" else 0.05,
                                focal_tau=0.55, absent_scale=0.55, seed=sd, log_curve_every=5,
                            ),
                        })
        g1 = _execute_batch(jobs1, pool, "Exp 1 Main Benchmark")
        exp1, exp1_rows = {}, []
        for reg, _ in regimes:
            exp1[reg] = {}
            for C in (0.5, 1.0):
                ck = f"C={C:.1f}"
                exp1[reg][ck] = {}
                for m_label, *_ in methods_exp1:
                    agg = _agg_runs(g1[(reg, ck, m_label)])
                    exp1[reg][ck][m_label] = agg
                    if C == 0.5 or m_label in ("2NN-FedAvg-SGD", "TabTF-FedAvg-Adam", "FedGuard-XAI-Exact20", "FedGuard-XAI"):
                        print(f"  {reg:8s} {ck} | {m_label:21s} | Acc={agg['accuracy_mean']:.4f} F-F1={agg['fraud_f1_mean']:.4f}±{agg['fraud_f1_std']:.3f} W-F1={agg['weighted_f1_mean']:.4f} PR={agg['pr_auc_mean']:.4f} MCC={agg['mcc_mean']:.4f}")
                    exp1_rows.append({
                        "regime": reg, "participation": ck, "method": m_label,
                        "params": agg["params"], "acc_mean": agg["accuracy_mean"], "acc_std": agg["accuracy_std"],
                        "fraud_prec_mean": agg["fraud_precision_mean"], "fraud_rec_mean": agg["fraud_recall_mean"],
                        "fraud_f1_mean": agg["fraud_f1_mean"], "fraud_f1_std": agg["fraud_f1_std"],
                        "weighted_f1_mean": agg["weighted_f1_mean"], "roc_auc_mean": agg["roc_auc_mean"],
                        "pr_auc_mean": agg["pr_auc_mean"], "mcc_mean": agg["mcc_mean"],
                        "fpr95_mean": agg["fpr_at_95_tpr_mean"], "time_sec_mean": agg["train_time_sec_mean"],
                        "comm_mb": agg["comm_mb_total_mean"],
                    })

        stat_tests = {}
        for reg, _ in regimes:
            stat_tests[reg] = {}
            for ck in ("C=0.5", "C=1.0"):
                fg = exp1[reg][ck]["FedGuard-XAI"]
                stat_tests[reg][ck] = {
                    f"vs_{bm}": {
                        "fraud_f1": _stat_tests(fg["fraud_f1_values"], exp1[reg][ck][bm]["fraud_f1_values"]),
                        "pr_auc": _stat_tests(fg["pr_auc_values"], exp1[reg][ck][bm]["pr_auc_values"]),
                        "mcc": _stat_tests(fg["mcc_values"], exp1[reg][ck][bm]["mcc_values"]),
                    }
                    for bm in ["2NN-FedAvg-SGD", "2NN-FedAvg-Adam", "2NN-FedProx", "FedGuard-XAI-Exact20"]
                }
        results["exp1_main_benchmark"] = exp1
        results["exp1_stat_tests"] = stat_tests
        pd.DataFrame(exp1_rows).to_csv(OUT_DIR / "table_exp1_main_benchmark.csv", index=False)

        # =====================================================================
        # EXP 2: Forensic Leakage Audit
        # =====================================================================
        print("\n=== [2] Forensic Leakage Audit ===")
        cfgs2 = [
            ("2NN-SGD-Leaky", "hasan_leaky", "2nn", "sgd"),
            ("2NN-SGD-Strict", "hasan_baseline", "2nn", "sgd"),
            ("2NN-Adam-Leaky", "hasan_leaky", "2nn", "adam"),
            ("2NN-Adam-Strict", "hasan_baseline", "2nn", "adam"),
            ("TabTF-Adam-Leaky", "hasan_leaky", "tabtf", "adam"),
            ("TabTF-Adam-Strict", "hasan_baseline", "tabtf", "adam"),
        ]
        jobs2 = [
            {
                "key": (lbl,), "dataset": "ethereum", "mode": mode, "regime": "dir_0.1", "seed": sd,
                "kwargs": dict(model_name=mn, algorithm="fedavg", local_opt=opt, rounds=80, lr=0.01, participation_rate=0.5, seed=sd, log_curve_every=20),
            }
            for lbl, mode, mn, opt in cfgs2 for sd in SEEDS_3
        ]
        g2 = _execute_batch(jobs2, pool, "Exp 2 Leakage Audit")
        exp2 = {lbl: _agg_runs(g2[(lbl,)]) for lbl, *_ in cfgs2}
        for lbl, agg in exp2.items():
            print(f"  {lbl:20s} | Acc={agg['accuracy_mean']:.4f} F-F1={agg['fraud_f1_mean']:.4f} W-F1={agg['weighted_f1_mean']:.4f} PR={agg['pr_auc_mean']:.4f}")
        results["exp2_leakage_audit"] = exp2

        # =====================================================================
        # EXP 3: Ablation Study (5 seeds, a=0.1 & a=0.01, C=0.5)
        # =====================================================================
        print("\n=== [3] Ablation Study ===")
        ab_cfgs = [
            ("V0_2NN_FedAvg_Hasan", "hasan_baseline", "2nn", "fedavg", "sgd", 0.01, 0.0, True),
            ("V1_2NN_FedAvg_CleanPrep", "fedguard_20", "2nn", "fedavg", "sgd", 0.01, 0.0, True),
            ("V2_FTGRN_FedAvg_CleanPrep", "fedguard_20", "ft_grn", "fedavg", "sgd", 0.03, 0.0, True),
            ("V3_FTGRN_FedLAProx_NoCV", "fedguard_20", "ft_grn", "fedla_prox", "sgd", 0.05, 0.02, False),
            ("V4_FTGRN_FedLAProx", "fedguard_20", "ft_grn", "fedla_prox", "sgd", 0.05, 0.02, True),
            ("V5_FedGuard_XAI_20Flags", "fedguard_20", "ft_grn", "fedguard", "sgd", 0.05, 0.02, True),
            ("V6_FedGuard_XAI_Full42", "fedguard_full", "ft_grn", "fedguard", "sgd", 0.05, 0.02, True),
        ]
        jobs3 = [
            {
                "key": (reg, vl), "dataset": "ethereum", "mode": mode, "regime": reg, "seed": sd,
                "kwargs": dict(
                    model_name=mn, algorithm=algo, local_opt=opt, rounds=rds, lr=lr,
                    participation_rate=0.5, prox_mu=mu, focal_tau=0.55, absent_scale=0.55,
                    use_control_variates=ucv, seed=sd, log_curve_every=20,
                ),
            }
            for reg, rds in [("dir_0.1", 100), ("dir_0.01", 110)]
            for vl, mode, mn, algo, opt, lr, mu, ucv in ab_cfgs
            for sd in SEEDS_5
        ]
        g3 = _execute_batch(jobs3, pool, "Exp 3 Ablation Study")
        exp3, exp3_rows = {}, []
        for reg, _ in [("dir_0.1", 100), ("dir_0.01", 110)]:
            exp3[reg] = {}
            for vl, *_ in ab_cfgs:
                agg = _agg_runs(g3[(reg, vl)])
                exp3[reg][vl] = agg
                print(f"  {reg:8s} | {vl:26s} | Acc={agg['accuracy_mean']:.4f} F-F1={agg['fraud_f1_mean']:.4f} PR={agg['pr_auc_mean']:.4f} MCC={agg['mcc_mean']:.4f}")
                exp3_rows.append({
                    "regime": reg, "variant": vl, "acc_mean": agg["accuracy_mean"],
                    "fraud_f1_mean": agg["fraud_f1_mean"], "fraud_f1_std": agg["fraud_f1_std"],
                    "pr_auc_mean": agg["pr_auc_mean"], "mcc_mean": agg["mcc_mean"],
                    "time_sec_mean": agg["train_time_sec_mean"],
                })
        results["exp3_ablation"] = exp3
        pd.DataFrame(exp3_rows).to_csv(OUT_DIR / "table_exp3_ablation.csv", index=False)

        # =====================================================================
        # EXP 4: Byzantine & Sybil Attack Robustness (3 seeds, a=0.1, C=1.0)
        # =====================================================================
        print("\n=== [4] Byzantine Robustness ===")
        attack_types = ["sign_flip", "label_flip"]
        mal_fracs = [0.0, 0.1, 0.2, 0.3]
        def_methods = [
            ("2NN-FedAvg", "hasan_baseline", "2nn", "fedavg", "sgd", 0.01),
            ("FT-GRN-FedAvg", "fedguard_20", "ft_grn", "fedavg", "sgd", 0.03),
            ("FT-GRN-CoordMedian", "fedguard_20", "ft_grn", "coord_median_laprox", "sgd", 0.05),
            ("FedGuard-TrustTrim", "fedguard_20", "ft_grn", "fedguard", "sgd", 0.05),
        ]
        jobs4 = [
            {
                "key": (atk, f"{int(mf*100)}%", dl), "dataset": "ethereum", "mode": mode, "regime": "dir_0.1", "seed": sd,
                "kwargs": dict(
                    model_name=mn, algorithm=algo, local_opt=opt, rounds=80, lr=lr,
                    participation_rate=1.0, prox_mu=0.02, focal_tau=0.55, absent_scale=0.55,
                    malicious_frac=mf, attack_type=atk if mf > 0 else "none", seed=sd, log_curve_every=20,
                ),
            }
            for atk in attack_types for mf in mal_fracs for dl, mode, mn, algo, opt, lr in def_methods for sd in SEEDS_3
        ]
        g4 = _execute_batch(jobs4, pool, "Exp 4 Byzantine Robustness")
        exp4, exp4_rows = {}, []
        for atk in attack_types:
            exp4[atk] = {}
            for mf in mal_fracs:
                mk = f"{int(mf*100)}%"
                exp4[atk][mk] = {}
                for dl, *_ in def_methods:
                    agg = _agg_runs(g4[(atk, mk, dl)])
                    exp4[atk][mk][dl] = agg
                    if mf in (0.0, 0.2, 0.3):
                        print(f"  {atk:10s} {mk:3s} | {dl:20s} | Acc={agg['accuracy_mean']:.4f} F-F1={agg['fraud_f1_mean']:.4f} PR={agg['pr_auc_mean']:.4f} MCC={agg['mcc_mean']:.4f}")
                    exp4_rows.append({
                        "attack": atk, "malicious_pct": mk, "method": dl,
                        "acc_mean": agg["accuracy_mean"], "fraud_f1_mean": agg["fraud_f1_mean"],
                        "pr_auc_mean": agg["pr_auc_mean"], "mcc_mean": agg["mcc_mean"],
                    })
        results["exp4_byzantine"] = exp4
        pd.DataFrame(exp4_rows).to_csv(OUT_DIR / "table_exp4_byzantine.csv", index=False)

        # =====================================================================
        # EXP 5: Differential Privacy Trade-off (3 seeds, a=0.1, C=0.5)
        # =====================================================================
        print("\n=== [5] Differential Privacy Trade-off ===")
        eps_list = [float("inf"), 10.0, 5.0, 2.0, 1.0]
        jobs5 = [
            {
                "key": ("inf" if np.isinf(eps) else f"{eps:.0f}",),
                "dataset": "ethereum", "mode": "fedguard_20", "regime": "dir_0.1", "seed": sd,
                "kwargs": dict(
                    model_name="ft_grn", algorithm="fedguard", rounds=80, lr=0.05,
                    participation_rate=0.5, prox_mu=0.02, focal_tau=0.55, absent_scale=0.55,
                    dp_epsilon=None if np.isinf(eps) else eps, dp_delta=1e-4, dp_clip=1.5,
                    seed=sd, log_curve_every=20,
                ),
            }
            for eps in eps_list for sd in SEEDS_3
        ]
        g5 = _execute_batch(jobs5, pool, "Exp 5 DP Trade-off")
        exp5, exp5_rows = {}, []
        for eps in eps_list:
            ek = "inf" if np.isinf(eps) else f"{eps:.0f}"
            runs = g5[(ek,)]
            agg = _agg_runs(runs)
            agg["dp_sigma"] = float(runs[0]["dp_sigma"])
            exp5[ek] = agg
            print(f"  eps={ek:3s} (sigma={agg['dp_sigma']:.3f}) | Acc={agg['accuracy_mean']:.4f} F-F1={agg['fraud_f1_mean']:.4f} PR={agg['pr_auc_mean']:.4f} MCC={agg['mcc_mean']:.4f}")
            exp5_rows.append({
                "epsilon": ek, "sigma": agg["dp_sigma"], "acc_mean": agg["accuracy_mean"],
                "fraud_f1_mean": agg["fraud_f1_mean"], "fraud_f1_std": agg["fraud_f1_std"],
                "pr_auc_mean": agg["pr_auc_mean"], "mcc_mean": agg["mcc_mean"],
            })
        results["exp5_dp_tradeoff"] = exp5
        pd.DataFrame(exp5_rows).to_csv(OUT_DIR / "table_exp5_dp_tradeoff.csv", index=False)

        # =====================================================================
        # EXP 6: Cross-Dataset Generalization — FuseChain (35,272 addresses)
        # =====================================================================
        print("\n=== [6] Cross-Dataset Generalization: FuseChain (35,272 rows) ===")
        fc_regimes = [("iid", 45), ("dir_0.1", 55), ("dir_0.01", 65)]
        fc_methods = [
            ("2NN-FedAvg-SGD", "2nn", "fedavg", "sgd", 0.01),
            ("2NN-FedAvg-Adam", "2nn", "fedavg", "adam", 0.01),
            ("TabTF-FedProx", "tabtf", "fedprox", "sgd", 0.01),
            ("FedGuard-XAI", "ft_grn", "fedguard", "sgd", 0.05),
        ]
        jobs6 = [
            {
                "key": (reg, ml), "dataset": "fusechain", "mode": "fusechain", "regime": reg, "seed": sd,
                "kwargs": dict(
                    model_name=mn, algorithm=algo, local_opt=opt, rounds=rds, lr=lr,
                    participation_rate=0.5, prox_mu=0.02 if algo == "fedguard" else 0.05,
                    focal_tau=0.55, absent_scale=0.55, seed=sd, log_curve_every=15,
                ),
            }
            for reg, rds in fc_regimes for ml, mn, algo, opt, lr in fc_methods for sd in SEEDS_3
        ]
        g6 = _execute_batch(jobs6, pool, "Exp 6 FuseChain Cross-Dataset")
        exp6, exp6_rows = {}, []
        for reg, _ in fc_regimes:
            exp6[reg] = {}
            for ml, *_ in fc_methods:
                agg = _agg_runs(g6[(reg, ml)])
                exp6[reg][ml] = agg
                print(f"  FuseChain {reg:8s} | {ml:16s} | Acc={agg['accuracy_mean']:.4f} F-F1={agg['fraud_f1_mean']:.4f} PR={agg['pr_auc_mean']:.4f} MCC={agg['mcc_mean']:.4f}")
                exp6_rows.append({
                    "regime": reg, "method": ml, "acc_mean": agg["accuracy_mean"],
                    "fraud_f1_mean": agg["fraud_f1_mean"], "fraud_f1_std": agg["fraud_f1_std"],
                    "pr_auc_mean": agg["pr_auc_mean"], "mcc_mean": agg["mcc_mean"],
                    "time_sec_mean": agg["train_time_sec_mean"],
                })
        results["exp6_fusechain"] = exp6
        pd.DataFrame(exp6_rows).to_csv(OUT_DIR / "table_exp6_fusechain.csv", index=False)

    # =========================================================================
    # EXP 7: Privacy-Preserving FedXAI-Consensus, Faithfulness & Local Instances
    # =========================================================================
    print("\n=== [7] FedXAI-Consensus Faithfulness, Stability & Local Explanations ===")
    X_tr, y_tr, X_te, y_te, feat_names = load_ethereum_data("fedguard_20", seed=42)
    baseline_vec = np.median(X_tr, axis=0).astype(np.float32)

    xai_importances, xai_gfa, xai_ig, trained_models = {}, {}, {}, {}
    for reg, rds in [("iid", 80), ("dir_1.0", 90), ("dir_0.1", 100), ("dir_0.01", 110)]:
        parts = _make_partitions(y_tr, reg, 20, 42)
        m_res, model, probs = run_federated_experiment(
            X_tr, y_tr, X_te, y_te, parts,
            model_name="ft_grn", algorithm="fedguard", rounds=rds, lr=0.05,
            participation_rate=0.5, prox_mu=0.02, focal_tau=0.55, absent_scale=0.55,
            seed=42, return_model=True,
        )
        cons, gfa_g, ig_g = compute_fedxai_consensus(
            model, X_tr, parts, baseline_vec, max_per_client=30, seed=42, dp_noise_scale=0.005
        )
        xai_importances[reg] = cons
        xai_gfa[reg] = gfa_g
        xai_ig[reg] = ig_g
        trained_models[reg] = (model, probs, m_res)

    stability = compute_rank_stability(xai_importances, top_k=5)
    print(f"  Cross-alpha Stability: Spearman rho={stability['mean_spearman_rho']:.4f}, Top-5 Jaccard={stability['mean_top5_jaccard']:.4f}")

    ref_model, ref_probs, _ = trained_models["dir_0.1"]
    rf_gini = compute_rf_gini_baseline(X_tr, y_tr, seed=42)
    rand_imp = np.random.default_rng(42).uniform(0, 1, size=X_tr.shape[1])
    rand_imp /= rand_imp.sum()

    faith = {
        "FedXAI-Consensus": evaluate_faithfulness(ref_model, X_te, xai_importances["dir_0.1"], baseline_vec, top_k=5),
        "Intrinsic-GFA": evaluate_faithfulness(ref_model, X_te, xai_gfa["dir_0.1"], baseline_vec, top_k=5),
        "Fed-IG": evaluate_faithfulness(ref_model, X_te, xai_ig["dir_0.1"], baseline_vec, top_k=5),
        "Centralized-RF-Gini": evaluate_faithfulness(ref_model, X_te, rf_gini, baseline_vec, top_k=5),
        "Random-Baseline": evaluate_faithfulness(ref_model, X_te, rand_imp, baseline_vec, top_k=5),
    }
    for k, f_res in faith.items():
        print(f"  Faithfulness | {k:20s} | DelAUC={f_res['deletion_auc']:.4f} InsAUC={f_res['insertion_auc']:.4f} Comp={f_res['comprehensiveness_top5']:.4f} Suff={f_res['sufficiency_top5']:.4f}")

    fraud_cands = np.where((y_te == 1) & (ref_probs > 0.85))[0]
    legit_cands = np.where((y_te == 0) & (ref_probs < 0.08))[0]
    idx_fraud = int(fraud_cands[0]) if len(fraud_cands) > 0 else int(np.argmax(ref_probs))
    idx_legit = int(legit_cands[0]) if len(legit_cands) > 0 else int(np.argmin(ref_probs))

    local_exps = {}
    for label, idx_i in [("fraud_instance", idx_fraud), ("legit_instance", idx_legit)]:
        x_inst = X_te[idx_i]
        shap_v, p_s = local_shapley_mc(ref_model, x_inst, baseline_vec, n_permutations=120, seed=42)
        lime_v, _ = local_lime_explanation(ref_model, x_inst, X_tr, num_samples=1000, seed=42)
        local_exps[label] = {
            "test_index": idx_i, "true_label": int(y_te[idx_i]), "pred_prob": float(p_s),
            "shapley": shap_v.tolist(), "lime": lime_v.tolist(),
        }

    order_01 = np.argsort(-xai_importances["dir_0.1"])
    top_features = [
        {
            "rank": int(r + 1), "feature": feat_names[j],
            "consensus_dir_0.1": float(xai_importances["dir_0.1"][j]),
            "gfa_dir_0.1": float(xai_gfa["dir_0.1"][j]),
            "ig_dir_0.1": float(xai_ig["dir_0.1"][j]),
            "rf_gini": float(rf_gini[j]),
            "consensus_iid": float(xai_importances["iid"][j]),
            "consensus_dir_0.01": float(xai_importances["dir_0.01"][j]),
        }
        for r, j in enumerate(order_01)
    ]

    results["exp7_xai"] = {
        "feature_names": feat_names,
        "global_importances": {k: v.tolist() for k, v in xai_importances.items()},
        "rf_gini": rf_gini.tolist(),
        "stability": stability,
        "faithfulness": faith,
        "top_features": top_features,
        "local_explanations": local_exps,
    }

    total_time = float(time.perf_counter() - t0_all)
    results["metadata"] = {
        "total_runtime_sec": total_time,
        "n_workers": N_WORKERS,
        "ethereum_features_20": load_ethereum_data("fedguard_20_exact", seed=42)[4],
        "ethereum_features_22": feat_names,
        "fusechain_num_features": len(load_fusechain_data(seed=42)[4]),
    }

    json_path = OUT_DIR / "all_results.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n=== ALL 7 EXPERIMENTS COMPLETE in {total_time / 60:.2f} min ===")
    print(f"Saved: {json_path}")


if __name__ == "__main__":
    main()

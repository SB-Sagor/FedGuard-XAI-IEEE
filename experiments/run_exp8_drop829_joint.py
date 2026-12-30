"""Exp 8: Leak-Free drop-829 (9,012 rows, ~40 clean features) Joint Benchmark.

Directly compares Nahiyan01's clean drop-829 + SCAFFOLD + XGBoost Oracle protocol
against our FT-GRN, FedLA-Prox-NoCV, and FedGuard-TrustTrim on identical splits.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

torch.set_num_threads(1)

from data.preprocessing import DATA_DIR, _clean_cat_series, _signed_log1p
from data.partitioning import describe_partitions, partition_dirichlet
from federated.algorithms import (
    build_model,
    evaluate_predictions,
    get_flat_params,
    predict_proba,
    run_federated_experiment,
    set_flat_params,
    set_seed,
)

OUT_DIR = ROOT / "outputs"
EXP8_JSON = OUT_DIR / "exp8_drop829_joint.json"
ALL_JSON = OUT_DIR / "all_results.json"
N_WORKERS = min(7, max(1, (os.cpu_count() or 4) - 2))


def load_ethereum_drop829(seed: int = 42, test_size: float = 0.2) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Load Kaggle Ethereum with all 829 missing-ERC20 fraud rows DROPPED (zero missingness leak)."""
    df = pd.read_csv(DATA_DIR / "transaction_dataset.csv")
    df.columns = [c.strip() for c in df.columns]
    for drop_col in ["Unnamed: 0", "Index"]:
        if drop_col in df.columns:
            df = df.drop(columns=[drop_col])

    # Drop the exact 829 rows missing ERC20 data (100% fraud artifact)
    df = df.loc[df["ERC20 uniq rec token name"].notna()].reset_index(drop=True)
    y = df["FLAG"].values.astype(np.int64)

    idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=test_size, stratify=y, random_state=seed)
    df_tr = df.iloc[idx_tr].copy()
    df_te = df.iloc[idx_te].copy()
    y_tr, y_te = y[idx_tr], y[idx_te]

    feat_names = []
    X_tr_cols, X_te_cols = [], []
    for c in df_tr.columns:
        if c in ("Address", "FLAG"):
            continue
        if pd.api.types.is_numeric_dtype(df_tr[c]):
            tr_v = df_tr[c].replace([np.inf, -np.inf], np.nan)
            te_v = df_te[c].replace([np.inf, -np.inf], np.nan)
            if (tr_v.fillna(0) == 0).all() or tr_v.nunique(dropna=True) <= 1:
                continue
            med = float(tr_v.median()) if tr_v.notna().any() else 0.0
            X_tr_cols.append(_signed_log1p(tr_v.fillna(med).values.astype(np.float64)))
            X_te_cols.append(_signed_log1p(te_v.fillna(med).values.astype(np.float64)))
            feat_names.append(c)
        else:
            tr_s = _clean_cat_series(df_tr[c])
            te_s = _clean_cat_series(df_te[c])
            freqs = tr_s.value_counts(normalize=True).to_dict()
            X_tr_cols.append(np.log1p(tr_s.map(freqs).fillna(0.0).values * 100.0))
            X_te_cols.append(np.log1p(te_s.map(freqs).fillna(0.0).values * 100.0))
            feat_names.append(c)

    X_tr = np.column_stack(X_tr_cols)
    X_te = np.column_stack(X_te_cols)
    for j in range(X_tr.shape[1]):
        q25, q50, q75 = np.percentile(X_tr[:, j], [25, 50, 75])
        iqr = q75 - q25
        scale = iqr if iqr > 1e-6 else (float(np.std(X_tr[:, j])) if np.std(X_tr[:, j]) > 1e-6 else 1.0)
        X_tr[:, j] = (X_tr[:, j] - q50) / scale
        X_te[:, j] = (X_te[:, j] - q50) / scale

    return np.clip(X_tr, -10.0, 10.0).astype(np.float32), y_tr, np.clip(X_te, -10.0, 10.0).astype(np.float32), y_te, feat_names


def run_scaffold_2nn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    partitions: List[np.ndarray],
    rounds: int = 160,
    lr: float = 0.03,
    local_epochs: int = 2,
    batch_size: int = 64,
    seed: int = 42,
) -> Dict:
    """Reproduce Nahiyan01's 2NN + SCAFFOLD cleanly in PyTorch on identical splits."""
    set_seed(seed)
    t0 = time.perf_counter()
    num_clients = len(partitions)
    X_tr_t = torch.from_numpy(X_train).float()
    y_tr_t = torch.from_numpy(y_train).long()
    X_te_t = torch.from_numpy(X_test).float()

    # Balanced class weights mirroring Nahiyan01's setup
    counts = torch.bincount(y_tr_t, minlength=2).float()
    cls_w = counts.sum() / (2.0 * counts.clamp(min=1.0))
    criterion = nn.CrossEntropyLoss(weight=cls_w)

    global_model = build_model("2nn", X_train.shape[1])
    local_model = build_model("2nn", X_train.shape[1])
    w_global = get_flat_params(global_model)
    c_global = torch.zeros_like(w_global)
    c_locals = [torch.zeros_like(w_global) for _ in range(num_clients)]

    for _ in range(rounds):
        deltas = []
        dcs = []
        sizes = []
        for cid, idx in enumerate(partitions):
            if len(idx) == 0:
                continue
            cx, cy = X_tr_t[idx], y_tr_t[idx]
            set_flat_params(local_model, w_global)
            local_model.train()
            opt = torch.optim.SGD(local_model.parameters(), lr=lr)
            corr = c_global - c_locals[cid]
            steps = 0
            for _ in range(local_epochs):
                perm = torch.randperm(cx.size(0))
                for s in range(0, cx.size(0), batch_size):
                    b = perm[s : s + batch_size]
                    opt.zero_grad(set_to_none=True)
                    loss = criterion(local_model(cx[b]), cy[b])
                    loss.backward()
                    off = 0
                    for p in local_model.parameters():
                        if p.grad is not None:
                            n = p.numel()
                            p.grad.add_(corr[off : off + n].view_as(p))
                            off += n
                    nn.utils.clip_grad_norm_(local_model.parameters(), max_norm=2.0)
                    opt.step()
                    steps += 1
            w_loc = get_flat_params(local_model)
            delta = w_loc - w_global
            denom = max(1e-4, steps * lr)
            c_new = c_locals[cid] - c_global - delta / denom
            c_norm = c_new.norm()
            if c_norm > 5.0:
                c_new = c_new * (5.0 / c_norm)
            dcs.append(c_new - c_locals[cid])
            c_locals[cid] = c_new
            deltas.append(delta)
            sizes.append(len(idx))

        tot = float(sum(sizes))
        agg = torch.zeros_like(w_global)
        for d, sz in zip(deltas, sizes):
            agg.add_(d, alpha=sz / tot)
        w_global = w_global + agg
        avg_dc = torch.stack(dcs, dim=0).mean(dim=0)
        c_global = c_global + avg_dc

    set_flat_params(global_model, w_global)
    probs = predict_proba(global_model, X_te_t)
    m = evaluate_predictions(y_test, probs)
    m["train_time_sec"] = float(time.perf_counter() - t0)
    return m


def _worker(job: Dict):
    torch.set_num_threads(1)
    sd = job["seed"]
    X_tr, y_tr, X_te, y_te, _ = load_ethereum_drop829(seed=sd)
    method = job["method"]
    alpha = job["alpha"]

    if method == "XGBoost-Centralized":
        t0 = time.perf_counter()
        pos_w = float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))
        clf = XGBClassifier(
            n_estimators=250, max_depth=5, learning_rate=0.06,
            subsample=0.85, colsample_bytree=0.85, scale_pos_weight=pos_w,
            eval_metric="logloss", random_state=sd, n_jobs=1,
        )
        clf.fit(X_tr, y_tr)
        probs = clf.predict_proba(X_te)[:, 1]
        m = evaluate_predictions(y_te, probs)
        m["train_time_sec"] = float(time.perf_counter() - t0)
        return job["key"], m

    parts = partition_dirichlet(y_tr, num_clients=20, alpha=alpha, min_samples=12, seed=sd)
    if method == "Nahiyan-2NN-SCAFFOLD":
        return job["key"], run_scaffold_2nn(X_tr, y_tr, X_te, y_te, parts, rounds=160, lr=0.03, seed=sd)

    if method == "2NN-FedAvg":
        return job["key"], run_federated_experiment(
            X_tr, y_tr, X_te, y_te, parts, model_name="2nn", algorithm="fedavg",
            local_opt="sgd", rounds=160, lr=0.03, participation_rate=1.0, seed=sd, log_curve_every=40,
        )
    if method == "FT-GRN-FedAvg":
        return job["key"], run_federated_experiment(
            X_tr, y_tr, X_te, y_te, parts, model_name="ft_grn", algorithm="fedavg",
            local_opt="sgd", rounds=160, lr=0.03, participation_rate=1.0, seed=sd, log_curve_every=40,
        )
    if method == "FT-GRN-FedLAProx-NoCV":
        return job["key"], run_federated_experiment(
            X_tr, y_tr, X_te, y_te, parts, model_name="ft_grn", algorithm="fedla_prox",
            local_opt="sgd", rounds=160, lr=0.04, participation_rate=1.0, prox_mu=0.02,
            focal_tau=0.55, absent_scale=0.55, use_control_variates=False, seed=sd, log_curve_every=40,
        )
    if method == "FedGuard-TrustTrim":
        return job["key"], run_federated_experiment(
            X_tr, y_tr, X_te, y_te, parts, model_name="ft_grn", algorithm="fedguard",
            local_opt="sgd", rounds=160, lr=0.04, participation_rate=1.0, prox_mu=0.02,
            focal_tau=0.55, absent_scale=0.55, use_control_variates=False, seed=sd, log_curve_every=40,
        )
    if method == "2NN-FedAvg-SF30":
        return job["key"], run_federated_experiment(
            X_tr, y_tr, X_te, y_te, parts, model_name="2nn", algorithm="fedavg",
            local_opt="sgd", rounds=120, lr=0.03, participation_rate=1.0,
            malicious_frac=0.3, attack_type="sign_flip", seed=sd, log_curve_every=40,
        )
    if method == "FedGuard-TrustTrim-SF30":
        return job["key"], run_federated_experiment(
            X_tr, y_tr, X_te, y_te, parts, model_name="ft_grn", algorithm="fedguard",
            local_opt="sgd", rounds=120, lr=0.04, participation_rate=1.0, prox_mu=0.02,
            focal_tau=0.55, absent_scale=0.55, use_control_variates=False,
            malicious_frac=0.3, attack_type="sign_flip", seed=sd, log_curve_every=40,
        )
    raise ValueError(method)


def _agg(runs: List[Dict]) -> Dict:
    out = {"n_seeds": len(runs)}
    for k in ["accuracy", "fraud_precision", "fraud_recall", "fraud_f1", "weighted_f1", "roc_auc", "pr_auc", "mcc", "train_time_sec"]:
        vals = np.array([r[k] for r in runs], dtype=np.float64)
        out[f"{k}_mean"] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return out


def main():
    t0 = time.perf_counter()
    X_tr0, y_tr0, X_te0, y_te0, feats = load_ethereum_drop829(seed=42)
    print(f"=== Exp 8: Leak-Free drop-829 Dataset ===")
    print(f"Clean rows: {len(y_tr0)+len(y_te0)} (Train={len(y_tr0)}, Test={len(y_te0)}), Features={len(feats)}, Fraud={np.concatenate([y_tr0,y_te0]).mean()*100:.2f}%")

    SEEDS = [42, 101, 202, 303, 404]
    alphas = [1.0, 0.1, 0.01]
    fl_methods = ["2NN-FedAvg", "Nahiyan-2NN-SCAFFOLD", "FT-GRN-FedAvg", "FT-GRN-FedLAProx-NoCV", "FedGuard-TrustTrim"]

    jobs = [{"key": ("centralized", "XGBoost-Centralized"), "method": "XGBoost-Centralized", "alpha": 1.0, "seed": sd} for sd in SEEDS]
    for a in alphas:
        for m in fl_methods:
            for sd in SEEDS:
                jobs.append({"key": (f"a={a}", m), "method": m, "alpha": a, "seed": sd})
    for m in ["2NN-FedAvg-SF30", "FedGuard-TrustTrim-SF30"]:
        for sd in [42, 101, 202]:
            jobs.append({"key": ("byz_sf30_a=0.1", m), "method": m, "alpha": 0.1, "seed": sd})

    print(f"Running {len(jobs)} jobs on {N_WORKERS} parallel CPU workers...")
    grouped: Dict[tuple, List[Dict]] = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        for key, res in pool.map(_worker, jobs, chunksize=1):
            grouped.setdefault(key, []).append(res)

    results = {"meta": {"clean_rows": int(len(y_tr0) + len(y_te0)), "num_features": len(feats), "fraud_rate": float(np.concatenate([y_tr0, y_te0]).mean()), "features": feats}}
    rows = []
    for key, runs in sorted(grouped.items()):
        reg, meth = key
        agg = _agg(runs)
        results.setdefault(reg, {})[meth] = agg
        print(f"  [{reg:14s}] {meth:24s} | Acc={agg['accuracy_mean']:.4f} F-F1={agg['fraud_f1_mean']:.4f}±{agg['fraud_f1_std']:.3f} PR={agg['pr_auc_mean']:.4f} ROC={agg['roc_auc_mean']:.4f} MCC={agg['mcc_mean']:.4f}")
        rows.append({
            "regime": reg, "method": meth, "acc_mean": agg["accuracy_mean"],
            "fraud_f1_mean": agg["fraud_f1_mean"], "fraud_f1_std": agg["fraud_f1_std"],
            "pr_auc_mean": agg["pr_auc_mean"], "roc_auc_mean": agg["roc_auc_mean"],
            "mcc_mean": agg["mcc_mean"], "time_sec_mean": agg["train_time_sec_mean"],
        })

    with open(EXP8_JSON, "w") as f:
        json.dump(results, f, indent=2)
    pd.DataFrame(rows).to_csv(OUT_DIR / "table_exp8_drop829_joint.csv", index=False)

    # Merge into master all_results.json
    with open(ALL_JSON) as f:
        master = json.load(f)
    master["exp8_drop829_joint"] = results
    with open(ALL_JSON, "w") as f:
        json.dump(master, f, indent=2)

    print(f"\n[DONE] Exp 8 saved to {EXP8_JSON} and merged into all_results.json in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()

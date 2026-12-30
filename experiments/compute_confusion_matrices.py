"""Compute exact test-set Confusion Matrices (TN, FP, FN, TP) for FedGuard-XAI vs Baselines."""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

torch.set_num_threads(1)

from data.preprocessing import load_ethereum_data, load_fusechain_data
from data.partitioning import partition_dirichlet, partition_iid
from federated.algorithms import run_federated_experiment

OUT_DIR = ROOT / "outputs"
OUT_JSON = OUT_DIR / "confusion_matrices.json"
N_WORKERS = min(7, max(1, (os.cpu_count() or 4) - 2))


def _run_cm_job(job: Dict):
    torch.set_num_threads(1)
    sd = job["seed"]
    if job["dataset"] == "ethereum":
        X_tr, y_tr, X_te, y_te, _ = load_ethereum_data(job["mode"], seed=sd)
    else:
        X_tr, y_tr, X_te, y_te, _ = load_fusechain_data(seed=sd)

    reg = job["regime"]
    if reg == "iid":
        parts = partition_iid(y_tr, num_clients=20, seed=sd)
    else:
        alpha = float(reg.split("_")[1])
        parts = partition_dirichlet(y_tr, num_clients=20, alpha=alpha, min_samples=12, seed=sd)

    res, _, probs = run_federated_experiment(
        X_tr, y_tr, X_te, y_te, parts,
        return_model=True,
        **job["kwargs"],
    )
    preds = (probs >= 0.5).astype(np.int64)
    cm = confusion_matrix(y_te, preds, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]

    return job["group"], job["label"], {
        "label": job["label"],
        "dataset": job["dataset"],
        "regime": reg,
        "test_total": int(len(y_te)),
        "actual_normal": int((y_te == 0).sum()),
        "actual_fraud": int((y_te == 1).sum()),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": float(res["accuracy"]),
        "fraud_precision": float(res["fraud_precision"]),
        "fraud_recall": float(res["fraud_recall"]),
        "fraud_f1": float(res["fraud_f1"]),
        "weighted_f1": float(res["weighted_f1"]),
        "pr_auc": float(res["pr_auc"]),
        "roc_auc": float(res["roc_auc"]),
        "mcc": float(res["mcc"]),
        "fpr": float(fp / max(1, fp + tn)),
        "fnr": float(fn / max(1, fn + tp)),
        "train_time_sec": float(res["train_time_sec"]),
        "params": int(res["params"]),
    }


def main():
    t0 = time.perf_counter()
    sd = 42
    jobs = [
        # Group 1: Kaggle Ethereum IID (C=0.5, 80 rounds)
        {"group": "kaggle_iid", "label": "2NN-FedAvg-SGD", "dataset": "ethereum", "mode": "hasan_baseline", "regime": "iid", "seed": sd,
         "kwargs": dict(model_name="2nn", algorithm="fedavg", local_opt="sgd", rounds=80, lr=0.01, participation_rate=0.5, seed=sd, log_curve_every=40)},
        {"group": "kaggle_iid", "label": "TabTF-FedAvg-Adam", "dataset": "ethereum", "mode": "hasan_baseline", "regime": "iid", "seed": sd,
         "kwargs": dict(model_name="tabtf", algorithm="fedavg", local_opt="adam", rounds=80, lr=0.01, participation_rate=0.5, seed=sd, log_curve_every=40)},
        {"group": "kaggle_iid", "label": "FedGuard-XAI-Exact20", "dataset": "ethereum", "mode": "fedguard_20_exact", "regime": "iid", "seed": sd,
         "kwargs": dict(model_name="ft_grn", algorithm="fedguard", local_opt="sgd", rounds=80, lr=0.05, participation_rate=0.5, prox_mu=0.02, focal_tau=0.55, absent_scale=0.55, seed=sd, log_curve_every=40)},
        {"group": "kaggle_iid", "label": "FedGuard-XAI", "dataset": "ethereum", "mode": "fedguard_20", "regime": "iid", "seed": sd,
         "kwargs": dict(model_name="ft_grn", algorithm="fedguard", local_opt="sgd", rounds=80, lr=0.05, participation_rate=0.5, prox_mu=0.02, focal_tau=0.55, absent_scale=0.55, seed=sd, log_curve_every=40)},

        # Group 2: Kaggle Ethereum Non-IID alpha=0.1 (C=0.5, 100 rounds)
        {"group": "kaggle_a01", "label": "2NN-FedAvg-SGD", "dataset": "ethereum", "mode": "hasan_baseline", "regime": "dir_0.1", "seed": sd,
         "kwargs": dict(model_name="2nn", algorithm="fedavg", local_opt="sgd", rounds=100, lr=0.01, participation_rate=0.5, seed=sd, log_curve_every=50)},
        {"group": "kaggle_a01", "label": "TabTF-FedAvg-Adam", "dataset": "ethereum", "mode": "hasan_baseline", "regime": "dir_0.1", "seed": sd,
         "kwargs": dict(model_name="tabtf", algorithm="fedavg", local_opt="adam", rounds=100, lr=0.01, participation_rate=0.5, seed=sd, log_curve_every=50)},
        {"group": "kaggle_a01", "label": "FedGuard-XAI-Exact20", "dataset": "ethereum", "mode": "fedguard_20_exact", "regime": "dir_0.1", "seed": sd,
         "kwargs": dict(model_name="ft_grn", algorithm="fedguard", local_opt="sgd", rounds=100, lr=0.05, participation_rate=0.5, prox_mu=0.02, focal_tau=0.55, absent_scale=0.55, seed=sd, log_curve_every=50)},
        {"group": "kaggle_a01", "label": "FedGuard-XAI", "dataset": "ethereum", "mode": "fedguard_20", "regime": "dir_0.1", "seed": sd,
         "kwargs": dict(model_name="ft_grn", algorithm="fedguard", local_opt="sgd", rounds=100, lr=0.05, participation_rate=0.5, prox_mu=0.02, focal_tau=0.55, absent_scale=0.55, seed=sd, log_curve_every=50)},

        # Group 3: Byzantine 30% Sign-Flip (alpha=0.1, C=1.0, 80 rounds)
        {"group": "byz_sign_flip_30", "label": "2NN-FedAvg", "dataset": "ethereum", "mode": "hasan_baseline", "regime": "dir_0.1", "seed": sd,
         "kwargs": dict(model_name="2nn", algorithm="fedavg", local_opt="sgd", rounds=80, lr=0.01, participation_rate=1.0, malicious_frac=0.3, attack_type="sign_flip", seed=sd, log_curve_every=40)},
        {"group": "byz_sign_flip_30", "label": "FT-GRN-FedAvg", "dataset": "ethereum", "mode": "fedguard_20", "regime": "dir_0.1", "seed": sd,
         "kwargs": dict(model_name="ft_grn", algorithm="fedavg", local_opt="sgd", rounds=80, lr=0.03, participation_rate=1.0, malicious_frac=0.3, attack_type="sign_flip", seed=sd, log_curve_every=40)},
        {"group": "byz_sign_flip_30", "label": "FT-GRN-CoordMedian", "dataset": "ethereum", "mode": "fedguard_20", "regime": "dir_0.1", "seed": sd,
         "kwargs": dict(model_name="ft_grn", algorithm="coord_median_laprox", local_opt="sgd", rounds=80, lr=0.05, participation_rate=1.0, prox_mu=0.02, focal_tau=0.55, absent_scale=0.55, malicious_frac=0.3, attack_type="sign_flip", seed=sd, log_curve_every=40)},
        {"group": "byz_sign_flip_30", "label": "FedGuard-TrustTrim", "dataset": "ethereum", "mode": "fedguard_20", "regime": "dir_0.1", "seed": sd,
         "kwargs": dict(model_name="ft_grn", algorithm="fedguard", local_opt="sgd", rounds=80, lr=0.05, participation_rate=1.0, prox_mu=0.02, focal_tau=0.55, absent_scale=0.55, malicious_frac=0.3, attack_type="sign_flip", seed=sd, log_curve_every=40)},

        # Group 4: Byzantine 30% Label-Flip (alpha=0.1, C=1.0, 80 rounds)
        {"group": "byz_label_flip_30", "label": "2NN-FedAvg", "dataset": "ethereum", "mode": "hasan_baseline", "regime": "dir_0.1", "seed": sd,
         "kwargs": dict(model_name="2nn", algorithm="fedavg", local_opt="sgd", rounds=80, lr=0.01, participation_rate=1.0, malicious_frac=0.3, attack_type="label_flip", seed=sd, log_curve_every=40)},
        {"group": "byz_label_flip_30", "label": "FT-GRN-CoordMedian", "dataset": "ethereum", "mode": "fedguard_20", "regime": "dir_0.1", "seed": sd,
         "kwargs": dict(model_name="ft_grn", algorithm="coord_median_laprox", local_opt="sgd", rounds=80, lr=0.05, participation_rate=1.0, prox_mu=0.02, focal_tau=0.55, absent_scale=0.55, malicious_frac=0.3, attack_type="label_flip", seed=sd, log_curve_every=40)},
        {"group": "byz_label_flip_30", "label": "FedGuard-TrustTrim", "dataset": "ethereum", "mode": "fedguard_20", "regime": "dir_0.1", "seed": sd,
         "kwargs": dict(model_name="ft_grn", algorithm="fedguard", local_opt="sgd", rounds=80, lr=0.05, participation_rate=1.0, prox_mu=0.02, focal_tau=0.55, absent_scale=0.55, malicious_frac=0.3, attack_type="label_flip", seed=sd, log_curve_every=40)},

        # Group 5: Cross-Dataset FuseChain alpha=0.1 (C=0.5, 55 rounds)
        {"group": "fusechain_a01", "label": "2NN-FedAvg-SGD", "dataset": "fusechain", "mode": "fusechain", "regime": "dir_0.1", "seed": sd,
         "kwargs": dict(model_name="2nn", algorithm="fedavg", local_opt="sgd", rounds=55, lr=0.01, participation_rate=0.5, seed=sd, log_curve_every=25)},
        {"group": "fusechain_a01", "label": "TabTF-FedProx", "dataset": "fusechain", "mode": "fusechain", "regime": "dir_0.1", "seed": sd,
         "kwargs": dict(model_name="tabtf", algorithm="fedprox", local_opt="sgd", rounds=55, lr=0.01, participation_rate=0.5, prox_mu=0.05, seed=sd, log_curve_every=25)},
        {"group": "fusechain_a01", "label": "FedGuard-XAI", "dataset": "fusechain", "mode": "fusechain", "regime": "dir_0.1", "seed": sd,
         "kwargs": dict(model_name="ft_grn", algorithm="fedguard", local_opt="sgd", rounds=55, lr=0.05, participation_rate=0.5, prox_mu=0.02, focal_tau=0.55, absent_scale=0.55, seed=sd, log_curve_every=25)},

        # Group 6: Cross-Dataset FuseChain alpha=0.01 (C=0.5, 65 rounds)
        {"group": "fusechain_a001", "label": "2NN-FedAvg-SGD", "dataset": "fusechain", "mode": "fusechain", "regime": "dir_0.01", "seed": sd,
         "kwargs": dict(model_name="2nn", algorithm="fedavg", local_opt="sgd", rounds=65, lr=0.01, participation_rate=0.5, seed=sd, log_curve_every=30)},
        {"group": "fusechain_a001", "label": "TabTF-FedProx", "dataset": "fusechain", "mode": "fusechain", "regime": "dir_0.01", "seed": sd,
         "kwargs": dict(model_name="tabtf", algorithm="fedprox", local_opt="sgd", rounds=65, lr=0.01, participation_rate=0.5, prox_mu=0.05, seed=sd, log_curve_every=30)},
        {"group": "fusechain_a001", "label": "FedGuard-XAI", "dataset": "fusechain", "mode": "fusechain", "regime": "dir_0.01", "seed": sd,
         "kwargs": dict(model_name="ft_grn", algorithm="fedguard", local_opt="sgd", rounds=65, lr=0.05, participation_rate=0.5, prox_mu=0.02, focal_tau=0.55, absent_scale=0.55, seed=sd, log_curve_every=30)},
    ]

    print(f"Computing {len(jobs)} exact test-set confusion matrices on {N_WORKERS} parallel workers (seed={sd})...")
    grouped: Dict[str, Dict] = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        for grp, lbl, entry in pool.map(_run_cm_job, jobs, chunksize=1):
            grouped.setdefault(grp, {})[lbl] = entry
            print(
                f"  [{grp:18s}] {lbl:21s} | "
                f"TN={entry['tn']:4d} FP={entry['fp']:4d} FN={entry['fn']:4d} TP={entry['tp']:4d} | "
                f"Rec={entry['fraud_recall']:.3f} F-F1={entry['fraud_f1']:.3f} W-F1={entry['weighted_f1']:.3f} MCC={entry['mcc']:.3f}"
            )

    with open(OUT_JSON, "w") as f:
        json.dump({"seed": sd, "groups": grouped}, f, indent=2)
    print(f"\nSaved exact confusion matrices to {OUT_JSON} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()

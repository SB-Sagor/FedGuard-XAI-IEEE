"""Generate fig9_threeway_drop829_comparison.png (300-DPI dual-panel 3-way comparison)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.8,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})


def main():
    e8 = json.load(open(OUT_DIR / "exp8_drop829_joint.json"))
    all_r = json.load(open(OUT_DIR / "all_results.json"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.9), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel (a): Leak-Free drop-829 Fraud F1 across alpha
    alphas = ["a=1.0", "a=0.1", "a=0.01"]
    a_labels = ["α = 1.0\n(Low Skew)", "α = 0.1\n(Moderate Skew)", "α = 0.01\n(Extreme Skew)"]
    methods = [
        ("2NN-FedAvg", "#94A3B8", "Baseline: 2NN-FedAvg"),
        ("Nahiyan-2NN-SCAFFOLD", "#D95F02", "Nahiyan01: 2NN-SCAFFOLD"),
        ("FT-GRN-FedAvg", "#1B9E77", "Ours: FT-GRN-FedAvg"),
        ("FT-GRN-FedLAProx-NoCV", "#2B8CBE", "Ours: FT-GRN + LA-Prox (NoCV)"),
        ("FedGuard-TrustTrim", "#0B5FA5", "Ours: FedGuard-TrustTrim"),
    ]
    x = np.arange(len(alphas))
    w = 0.16
    for i, (mk, col, lbl) in enumerate(methods):
        vals = np.array([e8[a][mk]["fraud_f1_mean"] for a in alphas])
        errs = np.array([e8[a][mk]["fraud_f1_std"] for a in alphas])
        lo = np.minimum(vals, errs)
        hi = np.minimum(1.0 - vals, errs)
        ax1.bar(x + (i - 2) * w, vals, w, yerr=[lo, hi], capsize=2, color=col, label=lbl, edgecolor="white", lw=0.6)

    xgb_f1 = e8["centralized"]["XGBoost-Centralized"]["fraud_f1_mean"]
    ax1.axhline(xgb_f1, color="#7C3AED", linestyle="--", lw=1.7, label=f"XGBoost Centralized Oracle ({xgb_f1:.3f})")
    ax1.set_xticks(x)
    ax1.set_xticklabels(a_labels)
    ax1.set_ylim(0, 1.08)
    ax1.set_ylabel("Minority Fraud F1-Score (5-Seed Mean)")
    ax1.set_title("(a) Leak-Free drop-829 Benchmark (9,012 Rows, Zero ERC20 Leak)")
    ax1.legend(loc="lower left", fontsize=7.0, frameon=True, ncol=2)

    # Panel (b): 6-Pillar Capability & Performance Scorecard (0 to 1.0)
    pillars = [
        "Non-IID α=0.1\nFraud F1",
        "Leak-Free α=0.01\nFraud F1",
        "30% Byzantine\nSign-Flip F1",
        "FuseChain 35K\nα=0.1 F1",
        "Formal DP\n(ε=10 F1)",
        "XAI Faithfulness\n(1 − DelAUC)",
    ]
    hasan = [
        all_r["exp1_main_benchmark"]["dir_0.1"]["C=0.5"]["2NN-FedAvg-SGD"]["fraud_f1_mean"],
        0.0,  # did not drop 829 leak
        all_r["exp4_byzantine"]["sign_flip"]["30%"]["2NN-FedAvg"]["fraud_f1_mean"],
        0.0,  # single dataset only
        0.0,  # no DP
        1.0 - all_r["exp7_xai"]["faithfulness"]["Centralized-RF-Gini"]["deletion_auc"],
    ]
    nahiyan = [
        0.914,  # Nahiyan01 published 38-feat SCAFFOLD drop-829 α=0.1
        0.910,  # Nahiyan01 published 38-feat SCAFFOLD drop-829 α=0.01 (500 CRs)
        0.0,    # no Byzantine test
        0.0,    # single dataset (Ethereum 9,841)
        0.0,    # no DP
        0.0,    # no Deletion AUC faithfulness
    ]
    ours = [
        all_r["exp1_main_benchmark"]["dir_0.1"]["C=0.5"]["FedGuard-XAI"]["fraud_f1_mean"],
        max(e8["a=0.01"][m]["fraud_f1_mean"] for m in ["FT-GRN-FedAvg", "FT-GRN-FedLAProx-NoCV", "FedGuard-TrustTrim"]),
        all_r["exp4_byzantine"]["sign_flip"]["30%"]["FedGuard-TrustTrim"]["fraud_f1_mean"],
        all_r["exp6_fusechain"]["dir_0.1"]["FedGuard-XAI"]["fraud_f1_mean"],
        all_r["exp5_dp_tradeoff"]["10"]["fraud_f1_mean"],
        1.0 - all_r["exp7_xai"]["faithfulness"]["Intrinsic-GFA"]["deletion_auc"],
    ]

    px = np.arange(len(pillars))
    bw = 0.25
    ax2.bar(px - bw, hasan, bw, color="#94A3B8", label="Hasan et al. (2026) Base")
    ax2.bar(px, nahiyan, bw, color="#D95F02", label="Nahiyan01 (Team Member)")
    ax2.bar(px + bw, ours, bw, color="#0B5FA5", label="FedGuard-XAI (Ours)")
    ax2.set_xticks(px)
    ax2.set_xticklabels(pillars, fontsize=7.0)
    ax2.set_ylim(0, 1.09)
    ax2.set_ylabel("Score / Coverage (0 = Not Evaluated)")
    ax2.set_title("(b) 3-Way Research Pillar Comparison")
    ax2.legend(loc="upper right", fontsize=7.3, frameon=True)

    fig.suptitle(
        "Best-of-Both Team Analysis: Hasan et al. (2026) vs. Nahiyan01 vs. FedGuard-XAI (SB-Sagor)",
        fontsize=11.5, fontweight="bold", color="#0B3B66", y=1.02,
    )
    fig.tight_layout()
    out_p = FIG_DIR / "fig9_threeway_drop829_comparison.png"
    fig.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_p}")


if __name__ == "__main__":
    main()

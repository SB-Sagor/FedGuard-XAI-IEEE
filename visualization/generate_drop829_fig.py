"""Generate clean public fig9_drop829_leakfree_benchmark.png (Base Paper vs FedGuard-XAI)."""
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
    "font.size": 8.9,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})


def main():
    e8 = json.load(open(OUT_DIR / "exp8_drop829_joint.json"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), gridspec_kw={"width_ratios": [1.22, 1.0]})

    alphas = ["a=1.0", "a=0.1", "a=0.01"]
    a_labels = ["α = 1.0\n(Low Skew)", "α = 0.1\n(Moderate Skew)", "α = 0.01\n(Extreme Skew)"]
    methods = [
        ("2NN-FedAvg", "#94A3B8", "Baseline: 2NN-FedAvg"),
        ("2NN-SCAFFOLD", "#D95F02", "Baseline: 2NN-SCAFFOLD"),
        ("FT-GRN-FedAvg", "#1B9E77", "Ours: FT-GRN-FedAvg"),
        ("FT-GRN-FedLAProx-NoCV", "#2B8CBE", "Ours: FT-GRN + LA-Prox (NoCV)"),
        ("FedGuard-TrustTrim", "#0B5FA5", "Ours: FedGuard-TrustTrim"),
    ]
    x = np.arange(len(alphas))
    w = 0.16
    for i, (mk, col, lbl) in enumerate(methods):
        key = mk if mk in e8["a=1.0"] else f"Nahiyan-{mk}"
        vals = np.array([e8[a][key]["fraud_f1_mean"] for a in alphas])
        errs = np.array([e8[a][key]["fraud_f1_std"] for a in alphas])
        lo = np.minimum(vals, errs)
        hi = np.minimum(1.0 - vals, errs)
        ax1.bar(x + (i - 2) * w, vals, w, yerr=[lo, hi], capsize=2, color=col, label=lbl, edgecolor="white", lw=0.6)

    xgb_f1 = e8["centralized"]["XGBoost-Centralized"]["fraud_f1_mean"]
    ax1.axhline(xgb_f1, color="#7C3AED", linestyle="--", lw=1.7, label=f"XGBoost Centralized Oracle ({xgb_f1:.3f})")
    ax1.set_xticks(x)
    ax1.set_xticklabels(a_labels)
    ax1.set_ylim(0, 1.08)
    ax1.set_ylabel("Minority Fraud F1-Score (5-Seed Mean)")
    ax1.set_title("(a) Leak-Free drop-829 Fraud F1 (9,012 Clean Rows)")
    ax1.legend(loc="lower left", fontsize=7.0, frameon=True, ncol=2)

    # Panel (b): PR-AUC & ROC-AUC on α=0.01 (Extreme Skew, drop-829)
    m_sub = ["2NN-FedAvg", "2NN-SCAFFOLD", "FT-GRN-FedAvg", "FT-GRN-FedLAProx-NoCV"]
    lbl_sub = ["2NN-\nFedAvg", "2NN-\nSCAFFOLD", "FT-GRN-\nFedAvg\n(Ours)", "FT-GRN+\nLA-Prox\n(Ours)"]
    prs = [e8["a=0.01"][m if m in e8["a=0.01"] else f"Nahiyan-{m}"]["pr_auc_mean"] for m in m_sub]
    rocs = [e8["a=0.01"][m if m in e8["a=0.01"] else f"Nahiyan-{m}"]["roc_auc_mean"] for m in m_sub]
    bx = np.arange(len(m_sub))
    bw = 0.34
    ax2.bar(bx - bw / 2, prs, bw, color="#0B5FA5", label="PR-AUC")
    ax2.bar(bx + bw / 2, rocs, bw, color="#1B9E77", label="ROC-AUC")
    for i, (pv, rv) in enumerate(zip(prs, rocs)):
        ax2.text(i - bw / 2, pv + 0.012, f"{pv:.3f}", ha="center", fontsize=6.9, fontweight="bold")
        ax2.text(i + bw / 2, rv + 0.012, f"{rv:.3f}", ha="center", fontsize=6.9, fontweight="bold")
    ax2.set_xticks(bx)
    ax2.set_xticklabels(lbl_sub, fontsize=7.8)
    ax2.set_ylim(0.75, 1.04)
    ax2.set_ylabel("Score (5-Seed Mean)")
    ax2.set_title("(b) Extreme Non-IID (α = 0.01, drop-829) Ranking Quality")
    ax2.legend(loc="lower right", fontsize=7.8, frameon=True)

    fig.suptitle(
        "Leak-Free drop-829 Evaluation (Zero ERC20 Missingness Shortcut, 40 Clean Features, C = 1.0)",
        fontsize=11.4, fontweight="bold", color="#0B3B66", y=1.02,
    )
    fig.tight_layout()
    out_p = FIG_DIR / "fig9_drop829_leakfree_benchmark.png"
    fig.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_p}")


if __name__ == "__main__":
    main()

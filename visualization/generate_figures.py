"""Generate 8 publication-grade 300-DPI IEEE figures directly from outputs/all_results.json."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# IEEE-clean publication styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLORS = {
    "FedGuard-XAI": "#0B5FA5",
    "FedGuard-XAI-Exact20": "#2B8CBE",
    "2NN-FedAvg-SGD": "#D95F02",
    "2NN-FedAvg": "#D95F02",
    "2NN-FedAvg-Adam": "#7570B3",
    "TabTF-FedAvg-SGD": "#E6AB02",
    "TabTF-FedAvg-Adam": "#C0392B",
    "2NN-FedProx": "#1B9E77",
    "TabTF-FedProx": "#666666",
    "FT-GRN-FedAvg": "#E6AB02",
    "FT-GRN-CoordMedian": "#1B9E77",
    "FedGuard-TrustTrim": "#0B5FA5",
}


def _box(ax, x, y, w, h, title, body, fc="#EAF2F8", ec="#0B5FA5", title_color="#0B3B66", fs=8.0):
    rect = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.015,rounding_size=0.018",
        linewidth=1.4, edgecolor=ec, facecolor=fc
    )
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=fs + 0.6, fontweight="bold", color=title_color)
    ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=fs - 0.5, color="#222222")


def fig1_architecture(data):
    fig, ax = plt.subplots(figsize=(11.5, 4.9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5, 0.955,
        "FedGuard-XAI: Drift-Resilient, Byzantine-Robust & Faithfully Explainable FL Architecture",
        ha="center", va="center", fontsize=12.0, fontweight="bold", color="#0B3B66",
    )

    # Panel backgrounds
    p1 = FancyBboxPatch((0.015, 0.08), 0.295, 0.80, boxstyle="round,pad=0.01,rounding_size=0.02",
                        lw=1.2, ec="#2B8CBE", fc="#F4F9FD", ls="--")
    p2 = FancyBboxPatch((0.335, 0.08), 0.325, 0.80, boxstyle="round,pad=0.01,rounding_size=0.02",
                        lw=1.2, ec="#1B9E77", fc="#F2FAF7", ls="--")
    p3 = FancyBboxPatch((0.685, 0.08), 0.30, 0.80, boxstyle="round,pad=0.01,rounding_size=0.02",
                        lw=1.2, ec="#C0392B", fc="#FDF5F4", ls="--")
    for p in (p1, p2, p3):
        ax.add_patch(p)

    ax.text(0.162, 0.85, "CLIENT NODES (Private On-Device)", ha="center", fontsize=9.2, fontweight="bold", color="#0B5FA5")
    ax.text(0.497, 0.85, "SECURE AGGREGATION SERVER", ha="center", fontsize=9.2, fontweight="bold", color="#117A65")
    ax.text(0.835, 0.85, "FEDXAI-CONSENSUS & AUDIT", ha="center", fontsize=9.2, fontweight="bold", color="#922B21")

    _box(ax, 0.035, 0.63, 0.255, 0.16, "1. Leakage-Free Heavy-Tail Prep",
         "Train-fold Median Impute + ERC20\nMissingness Flag + Signed-log1p\nRobustScaler + Clip [-10, 10]", fc="#E8F4FA", ec="#2B8CBE")
    _box(ax, 0.035, 0.40, 0.255, 0.17, "2. FT-GRN with Intrinsic GFA",
         "Per-feature Tokenization + Softmax\nGated Feature Attention g(x)\n2x GLU-LayerNorm-Residual Blocks", fc="#DCEEFB", ec="#0B5FA5")
    _box(ax, 0.035, 0.14, 0.255, 0.19, "3. FedLA-Prox Local Objective",
         "Smoothed Logit-Adjusted Focal Loss\n+ Absent-Class Guard + Proximal mu\n+ Control Variates (c - c_k) + Clip", fc="#E8F4FA", ec="#0B5FA5")

    _box(ax, 0.355, 0.60, 0.285, 0.18, "4. TrustTrim Robust Aggregator",
         "Adaptive Norm Clip + Coordinate\nMedian Reference + Cosine Trust\ns_k = max(0, cos)^p + Trimmed Mean", fc="#E6F5EF", ec="#1B9E77", title_color="#0E6251")
    _box(ax, 0.355, 0.36, 0.285, 0.17, "5. Formal (epsilon, delta)-DP",
         "L2 Update Clipping C + Gaussian\nNoise N(0, (sigma*C/M)^2 I)\nSubsampled Gaussian RDP Accounting", fc="#E6F5EF", ec="#1B9E77", title_color="#0E6251")
    _box(ax, 0.355, 0.14, 0.285, 0.15, "6. FedAvgM Global Update",
         "Server Momentum (beta=0.5) +\nCosine LR Decay + Damped\nControl-Variate Broadcast", fc="#D1EFE4", ec="#117A65", title_color="#0E6251")

    _box(ax, 0.705, 0.58, 0.26, 0.20, "7. Privacy-Preserving FedXAI",
         "On-Client GFA + |Integrated Grads|\nOnly DP 1D Summaries Shared\nZero Raw Transaction Exposure", fc="#FCECE9", ec="#C0392B", title_color="#78281F")
    _box(ax, 0.705, 0.35, 0.26, 0.16, "8. Quantitative Faithfulness",
         "Deletion AUC & Insertion AUC\nComprehensiveness & Sufficiency\nCross-alpha Spearman rho / Jaccard", fc="#FCECE9", ec="#C0392B", title_color="#78281F")
    _box(ax, 0.705, 0.14, 0.26, 0.15, "9. Local Case Explanations",
         "Exact Eq.(5) MC Shapley & Eq.(6)\nLIME Surrogate for Fraud Alerts\nRegulatory / Audit Readiness", fc="#F9DFDA", ec="#922B21", title_color="#78281F")

    # Arrows
    akw = dict(arrowstyle="-|>", lw=1.4, color="#333333", mutation_scale=12)
    ax.annotate("", xy=(0.162, 0.575), xytext=(0.162, 0.63), arrowprops=akw)
    ax.annotate("", xy=(0.162, 0.335), xytext=(0.162, 0.40), arrowprops=akw)
    ax.annotate("", xy=(0.353, 0.69), xytext=(0.292, 0.24), arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#0B5FA5", connectionstyle="arc3,rad=0.14", mutation_scale=12))
    ax.text(0.322, 0.47, "Deltas\nΔ_k^t", ha="center", va="center", fontsize=7.0, color="#0B5FA5", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#0B5FA5", lw=0.6))
    ax.annotate("", xy=(0.497, 0.535), xytext=(0.497, 0.60), arrowprops=akw)
    ax.annotate("", xy=(0.497, 0.295), xytext=(0.497, 0.36), arrowprops=akw)
    ax.annotate("", xy=(0.292, 0.46), xytext=(0.353, 0.20), arrowprops=dict(arrowstyle="-|>", lw=1.4, color="#117A65", ls="--", connectionstyle="arc3,rad=-0.12", mutation_scale=11))
    ax.text(0.322, 0.115, "w^{t+1}, c", ha="center", va="center", fontsize=6.9, color="#117A65", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#117A65", lw=0.6))
    ax.annotate("", xy=(0.703, 0.68), xytext=(0.642, 0.22), arrowprops=dict(arrowstyle="-|>", lw=1.5, color="#C0392B", connectionstyle="arc3,rad=-0.12", mutation_scale=12))
    ax.annotate("", xy=(0.835, 0.515), xytext=(0.835, 0.58), arrowprops=akw)
    ax.annotate("", xy=(0.835, 0.295), xytext=(0.835, 0.35), arrowprops=akw)

    ax.text(0.5, 0.03,
            "Key Advance over Hasan et al. (2026): Replaces vanilla FedAvg + unnormalized TabTF/2NN + centralized RF/Shapash "
            "with drift-resilient, Byzantine-robust, formally DP, and quantitatively faithful FL-XAI.",
            ha="center", va="center", fontsize=8.0, style="italic", color="#444444")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig2_convergence_curves(data):
    exp1 = data["exp1_main_benchmark"]
    regimes = [
        ("iid", "(a) IID (C = 0.5)"),
        ("dir_1.0", "(b) Low Non-IID, α = 1.0 (C = 0.5)"),
        ("dir_0.1", "(c) Moderate Non-IID, α = 0.1 (C = 0.5)"),
        ("dir_0.01", "(d) Extreme Non-IID, α = 0.01 (C = 0.5)"),
    ]
    plot_methods = [
        ("FedGuard-XAI", "-", 2.3),
        ("FedGuard-XAI-Exact20", "--", 1.8),
        ("2NN-FedAvg-SGD", "-.", 1.6),
        ("2NN-FedAvg-Adam", ":", 1.6),
        ("TabTF-FedAvg-Adam", "--", 1.5),
        ("2NN-FedProx", "-.", 1.5),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6))
    for ax, (reg, title) in zip(axes.flat, regimes):
        for m, ls, lw in plot_methods:
            c = exp1[reg]["C=0.5"][m]["curves"]
            ax.plot(c["rounds"], c["fraud_f1"], linestyle=ls, linewidth=lw,
                    color=COLORS.get(m, "#333333"), label=m)
        ax.set_title(title)
        ax.set_xlabel("Communication Round")
        ax.set_ylabel("Minority Fraud F1-Score")
        ax.set_ylim(-0.03, 1.02)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.01), frameon=True)
    fig.suptitle("Convergence of Minority Fraud F1-Score Across Data Heterogeneity Regimes (Kaggle Ethereum)",
                 fontsize=12, fontweight="bold", y=1.06)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_convergence_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig3_noniid_comparison(data):
    exp1 = data["exp1_main_benchmark"]
    regimes = ["iid", "dir_1.0", "dir_0.1", "dir_0.01"]
    reg_labels = ["IID", "α = 1.0", "α = 0.1", "α = 0.01"]
    methods = [
        "2NN-FedAvg-SGD",
        "TabTF-FedAvg-Adam",
        "2NN-FedProx",
        "FedGuard-XAI-Exact20",
        "FedGuard-XAI",
    ]
    metrics = [
        ("fraud_f1_mean", "Minority Fraud F1 (Key Metric)"),
        ("pr_auc_mean", "PR-AUC (Imbalance-Sensitive)"),
        ("mcc_mean", "Matthews Correlation (MCC)"),
        ("weighted_f1_mean", "Weighted F1 (Hasan et al. Metric)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.6))
    x = np.arange(len(regimes))
    width = 0.155
    for ax, (mk, mtitle) in zip(axes.flat, metrics):
        for i, m in enumerate(methods):
            vals = [exp1[r]["C=0.5"][m][mk] for r in regimes]
            errs = [exp1[r]["C=0.5"][m].get(mk.replace("_mean", "_std"), 0.0) for r in regimes]
            ax.bar(x + (i - 2) * width, vals, width=width, yerr=errs, capsize=2,
                   color=COLORS[m], label=m, edgecolor="white", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(reg_labels)
        ax.set_title(mtitle)
        ax.set_ylim(-0.05 if "mcc" in mk else 0.0, 1.06)
        ax.set_ylabel("Score")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.01), frameon=True, fontsize=8.0)
    fig.suptitle("Exposing Weighted-Metric Collapse vs. True Minority Fraud Detection (C = 0.5, Partial Participation)",
                 fontsize=12, fontweight="bold", y=1.06)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_noniid_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig4_ablation_and_efficiency(data):
    exp3 = data["exp3_ablation"]
    exp1 = data["exp1_main_benchmark"]
    labels_short = [
        ("V0_2NN_FedAvg_Hasan", "V0\n2NN+FedAvg\n(Hasan)"),
        ("V1_2NN_FedAvg_CleanPrep", "V1\n+Clean\nPrep"),
        ("V2_FTGRN_FedAvg_CleanPrep", "V2\n+FT-GRN\n(GFA)"),
        ("V3_FTGRN_FedLAProx_NoCV", "V3\n+LA-Prox\n(No CV)"),
        ("V4_FTGRN_FedLAProx", "V4\n+LA-Prox\n(+CV)"),
        ("V5_FedGuard_XAI_20Flags", "V5\n+TrustTrim\n(20+Flags)"),
        ("V6_FedGuard_XAI_Full42", "V6\nFull-42\nFeatures"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.9), gridspec_kw={"width_ratios": [1.35, 1.0]})
    x = np.arange(len(labels_short))
    w = 0.36
    f1_01 = [exp3["dir_0.1"][k]["fraud_f1_mean"] for k, _ in labels_short]
    f1_001 = [exp3["dir_0.01"][k]["fraud_f1_mean"] for k, _ in labels_short]
    ax1.bar(x - w / 2, f1_01, w, color="#0B5FA5", label="α = 0.1 (Moderate)")
    ax1.bar(x + w / 2, f1_001, w, color="#1B9E77", label="α = 0.01 (Extreme)")
    for i, (v1, v2) in enumerate(zip(f1_01, f1_001)):
        ax1.text(i - w / 2, v1 + 0.018, f"{v1:.2f}", ha="center", fontsize=6.7, fontweight="bold")
        ax1.text(i + w / 2, v2 + 0.018, f"{v2:.2f}", ha="center", fontsize=6.7, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([s for _, s in labels_short], fontsize=7.6)
    ax1.set_ylim(0, 1.08)
    ax1.set_ylabel("Minority Fraud F1-Score")
    ax1.set_title("(a) Incremental Component Ablation Study")
    ax1.legend(loc="upper left")

    # Panel (b): Efficiency Pareto — Fraud F1 vs Training Time (α=0.1, C=0.5)
    offsets = {
        "FedGuard-XAI": (0, 0.055),
        "FedGuard-XAI-Exact20": (2, -0.095),
        "2NN-FedAvg-Adam": (6, 0.045),
        "2NN-FedAvg-SGD": (11, 0.045),
        "2NN-FedProx": (12, -0.01),
        "TabTF-FedAvg-SGD": (-2, 0.075),
        "TabTF-FedAvg-Adam": (-2, -0.095),
        "TabTF-FedProx": (-4, 0.075),
    }
    for m, d in exp1["dir_0.1"]["C=0.5"].items():
        t_s = d["train_time_sec_mean"]
        f1 = d["fraud_f1_mean"]
        sz = max(60, min(550, d["params"] / 400.0))
        ax2.scatter(t_s, f1, s=sz, color=COLORS.get(m, "#333"), alpha=0.85, edgecolors="black", linewidths=0.8)
        dx, dy = offsets.get(m, (0, 0.05))
        ax2.annotate(
            f"{m}\n({d['model_kb']:.0f} KB)",
            (t_s, f1), xytext=(t_s + dx, f1 + dy),
            ha="center", va="center", fontsize=6.5,
        )
    ax2.set_xlim(-5, 97)
    ax2.set_xlabel("Total Training Time (sec, 100 CRs, α=0.1)")
    ax2.set_ylabel("Minority Fraud F1-Score")
    ax2.set_ylim(-0.07, 1.07)
    ax2.set_title("(b) Accuracy vs. Latency & Size (Bubble = Params)")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_ablation_and_efficiency.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig5_byzantine_and_dp(data):
    exp4 = data["exp4_byzantine"]
    exp5 = data["exp5_dp_tradeoff"]
    fracs = ["0%", "10%", "20%", "30%"]
    fx = [0, 10, 20, 30]
    defs = [
        ("FedGuard-TrustTrim", "o-", 2.3),
        ("FT-GRN-CoordMedian", "s--", 1.8),
        ("FT-GRN-FedAvg", "^-.", 1.6),
        ("2NN-FedAvg", "x:", 1.8),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3))
    for ax, atk, title in [
        (axes[0], "sign_flip", "(a) Sign-Flip Poisoning (α=0.1)"),
        (axes[1], "label_flip", "(b) Label-Flip Sybil Attack (α=0.1)"),
    ]:
        for m, fmt, lw in defs:
            ys = [exp4[atk][f][m]["fraud_f1_mean"] for f in fracs]
            ax.plot(fx, ys, fmt, lw=lw, markersize=6, color=COLORS[m], label=m)
        ax.set_xlabel("Malicious Clients (%)")
        ax.set_ylabel("Minority Fraud F1-Score")
        ax.set_xticks(fx)
        ax.set_ylim(-0.03, 1.02)
        ax.set_title(title)
    axes[0].legend(loc="lower left", fontsize=7.6)

    # Panel (c): DP Privacy-Utility Trade-off
    eps_keys = ["1", "2", "5", "10", "inf"]
    eps_labels = ["ε=1", "ε=2", "ε=5", "ε=10", "Non-DP\n(ε=∞)"]
    ex = np.arange(len(eps_keys))
    f1s = [exp5[k]["fraud_f1_mean"] for k in eps_keys]
    prs = [exp5[k]["pr_auc_mean"] for k in eps_keys]
    accs = [exp5[k]["accuracy_mean"] for k in eps_keys]
    axes[2].plot(ex, accs, "s--", lw=1.8, color="#1B9E77", label="Accuracy")
    axes[2].plot(ex, prs, "^-.", lw=1.8, color="#D95F02", label="PR-AUC")
    axes[2].plot(ex, f1s, "o-", lw=2.3, color="#0B5FA5", label="Fraud F1")
    axes[2].set_xticks(ex)
    axes[2].set_xticklabels(eps_labels)
    axes[2].set_ylim(0.0, 1.05)
    axes[2].set_xlabel("Privacy Budget (δ = 10⁻⁴)")
    axes[2].set_ylabel("Score")
    axes[2].set_title("(c) RDP Privacy–Utility Trade-off")
    axes[2].legend(loc="lower right", fontsize=7.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_byzantine_and_dp.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig6_cross_dataset_fusechain(data):
    exp6 = data["exp6_fusechain"]
    regimes = ["iid", "dir_0.1", "dir_0.01"]
    rlabels = ["IID", "Non-IID α = 0.1", "Extreme Non-IID α = 0.01"]
    methods = ["2NN-FedAvg-SGD", "2NN-FedAvg-Adam", "TabTF-FedProx", "FedGuard-XAI"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))
    x = np.arange(len(regimes))
    w = 0.19
    for i, m in enumerate(methods):
        f1s = [exp6[r][m]["fraud_f1_mean"] for r in regimes]
        prs = [exp6[r][m]["pr_auc_mean"] for r in regimes]
        ax1.bar(x + (i - 1.5) * w, f1s, w, color=COLORS[m], label=m, edgecolor="white")
        ax2.bar(x + (i - 1.5) * w, prs, w, color=COLORS[m], label=m, edgecolor="white")
    for ax, title, yl in [
        (ax1, "(a) FuseChain (35,272 Addresses) — Fraud F1", "Minority Scam F1-Score"),
        (ax2, "(b) FuseChain (35,272 Addresses) — PR-AUC", "PR-AUC"),
    ]:
        ax.set_xticks(x)
        ax.set_xticklabels(rlabels)
        ax.set_ylim(0, 1.06)
        ax.set_title(title)
        ax.set_ylabel(yl)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.08), frameon=True)
    fig.tight_layout(rect=[0, 0, 1, 0.99])
    fig.savefig(FIG_DIR / "fig6_cross_dataset_fusechain.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig7_fedxai_global_faithfulness(data):
    xai = data["exp7_xai"]
    top_f = xai["top_features"][:12][::-1]
    names = [f["feature"].replace("Time Diff between first and last (Mins)", "Time Diff (Mins)")
             .replace("Unique Received From Addresses", "Uniq Rec From Addr")
             .replace("Unique Sent To Addresses", "Uniq Sent To Addr")
             .replace("Avg min between received tnx", "Avg min betw rec tnx")
             .replace("Avg min between sent tnx", "Avg min betw sent tnx")
             .replace("ERC20 total Ether sent contract", "ERC20 Eth sent contract")
             .replace("ERC20 total Ether received", "ERC20 Eth received")
             .replace("ERC20 most sent token type", "ERC20 most sent token")
             .replace("ERC20 uniq rec token name", "ERC20 uniq rec token")
             .replace("avg value sent to contract", "Avg val sent contract")
             .replace("Number of Created Contracts", "Created Contracts")
             for f in top_f]

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.7), gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]})
    y = np.arange(len(top_f))
    axes[0].barh(y, [f["consensus_dir_0.1"] for f in top_f], height=0.68, color="#0B5FA5", label="FedXAI-Consensus (α=0.1)")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(names, fontsize=7.8)
    axes[0].set_xlabel("Normalized Attribution Weight")
    axes[0].set_title("(a) Top-12 FedXAI-Consensus Features")

    faith = xai["faithfulness"]
    f_styles = [
        ("FedXAI-Consensus", "#0B5FA5", "-", 2.3),
        ("Intrinsic-GFA", "#2B8CBE", "--", 1.8),
        ("Fed-IG", "#1B9E77", "-.", 1.6),
        ("Centralized-RF-Gini", "#D95F02", ":", 1.9),
        ("Random-Baseline", "#7F8C8D", "--", 1.4),
    ]
    for k, col, ls, lw in f_styles:
        fd = faith[k]
        axes[1].plot(fd["curve_fractions"], fd["deletion_curve"], color=col, linestyle=ls, lw=lw,
                     label=f"{k} ({fd['deletion_auc']:.3f})")
        axes[2].plot(fd["curve_fractions"], fd["insertion_curve"], color=col, linestyle=ls, lw=lw,
                     label=f"{k} ({fd['insertion_auc']:.3f})")

    axes[1].set_title("(b) Deletion Curve (Lower AUC = Better)")
    axes[1].set_xlabel("Fraction of Top Features Masked")
    axes[1].set_ylabel("Mean Predicted Confidence")
    axes[1].set_ylim(0.60, 0.945)
    axes[1].legend(fontsize=6.9, loc="lower left", frameon=True)

    axes[2].set_title("(c) Insertion Curve (Higher AUC = Better)")
    axes[2].set_xlabel("Fraction of Top Features Revealed")
    axes[2].set_ylabel("Mean Predicted Confidence")
    axes[2].legend(fontsize=7.0, loc="lower right")

    stab = xai["stability"]
    fig.suptitle(
        f"Privacy-Preserving FedXAI-Consensus & Faithfulness Evaluation  "
        f"(Cross-α Stability: Spearman ρ = {stab['mean_spearman_rho']:.3f}, Top-5 Jaccard = {stab['mean_top5_jaccard']:.3f})",
        fontsize=11.0, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_fedxai_global_faithfulness.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig8_local_explanations(data):
    xai = data["exp7_xai"]
    fnames = [n.replace("Time Diff between first and last (Mins)", "Time Diff (Mins)")
              .replace("Unique Received From Addresses", "Uniq Rec From Addr")
              .replace("Unique Sent To Addresses", "Uniq Sent To Addr")
              .replace("Avg min between received tnx", "Avg min betw rec tnx")
              .replace("Avg min between sent tnx", "Avg min betw sent tnx")
              .replace("ERC20 total Ether sent contract", "ERC20 Eth sent contract")
              .replace("ERC20 total Ether received", "ERC20 Eth received")
              .replace("ERC20 most sent token type", "ERC20 most sent token")
              .replace("ERC20 uniq rec token name", "ERC20 uniq rec token")
              .replace("avg value sent to contract", "Avg val sent contract")
              .replace("Number of Created Contracts", "Created Contracts")
              for n in xai["feature_names"]]

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 6.8))
    cases = [
        ("fraud_instance", "shapley", axes[0, 0], "(a) Fraud Alert — MC Shapley (Eq. 5)"),
        ("fraud_instance", "lime", axes[0, 1], "(b) Fraud Alert — Local LIME (Eq. 6)"),
        ("legit_instance", "shapley", axes[1, 0], "(c) Legitimate Account — MC Shapley (Eq. 5)"),
        ("legit_instance", "lime", axes[1, 1], "(d) Legitimate Account — Local LIME (Eq. 6)"),
    ]
    for ckey, mkey, ax, title in cases:
        inst = xai["local_explanations"][ckey]
        vals = np.array(inst[mkey])
        top_idx = np.argsort(-np.abs(vals))[:9][::-1]
        v_top = vals[top_idx]
        n_top = [fnames[j] for j in top_idx]
        bar_cols = ["#C0392B" if v > 0 else "#2B8CBE" for v in v_top]
        ax.barh(np.arange(len(v_top)), v_top, color=bar_cols, height=0.68)
        ax.axvline(0.0, color="#333333", lw=0.9)
        ax.set_yticks(np.arange(len(v_top)))
        ax.set_yticklabels(n_top, fontsize=7.8)
        ax.set_title(f"{title}\n(Test ID #{inst['test_index']}, True={inst['true_label']}, P(Fraud)={inst['pred_prob']:.3f})", fontsize=9.2)
        ax.set_xlabel("Attribution Toward Fraud Class (Red: +Fraud, Blue: −Fraud)")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig8_local_explanations.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    with open(OUT_DIR / "all_results.json") as f:
        data = json.load(f)
    fig1_architecture(data)
    fig2_convergence_curves(data)
    fig3_noniid_comparison(data)
    fig4_ablation_and_efficiency(data)
    fig5_byzantine_and_dp(data)
    fig6_cross_dataset_fusechain(data)
    fig7_fedxai_global_faithfulness(data)
    fig8_local_explanations(data)
    print(f"Generated all 8 300-DPI IEEE figures in {FIG_DIR}")


if __name__ == "__main__":
    main()

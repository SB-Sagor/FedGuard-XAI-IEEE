"""Generate 3 crisp 300-DPI Confusion Matrix heatmap figures from outputs/confusion_matrices.json."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent.parent
CM_JSON = ROOT / "outputs" / "confusion_matrices.json"
FIG_DIR = ROOT / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CMAP = LinearSegmentedColormap.from_list("ieee_blue", ["#F4F8FB", "#AED6F1", "#2E86C1", "#0B3B66"])

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.8,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.3,
})


def _draw_cm(ax, entry, title, accent_color="#0B3B66"):
    tn, fp, fn, tp = entry["tn"], entry["fp"], entry["fn"], entry["tp"]
    mat = np.array([[tn, fp], [fn, tp]], dtype=np.float64)
    row_sums = mat.sum(axis=1, keepdims=True)
    norm = np.divide(mat, row_sums, out=np.zeros_like(mat), where=row_sums > 0)

    ax.imshow(norm, cmap=CMAP, vmin=0.0, vmax=1.0, aspect="auto")

    cell_tags = [["TN", "FP\n(False Alarm)"], ["FN\n(Missed Fraud)", "TP\n(Caught Fraud)"]]
    counts = [[tn, fp], [fn, tp]]
    for r in range(2):
        for c in range(2):
            v = norm[r, c]
            # High-contrast text: bright gold/yellow for severe missed-fraud cells on dark blue
            if r == 1 and c == 0 and v > 0.58:
                txt_col = "#FFE066"
            elif r == 1 and c == 0 and v > 0.50:
                txt_col = "#991B1B"
            else:
                txt_col = "white" if v > 0.58 else "#0F172A"
            ax.text(
                c, r,
                f"{counts[r][c]:,}\n({v * 100:.1f}%)\n{cell_tags[r][c]}",
                ha="center", va="center", fontsize=7.6,
                fontweight="bold" if (r == c or (r == 1 and c == 0 and v > 0.5)) else "normal",
                color=txt_col,
            )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Pred: Normal", "Pred: Fraud"], fontsize=7.7)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Actual: Normal", "Actual: Fraud"], fontsize=7.7)

    # Color border for winner vs baseline
    for sp in ax.spines.values():
        sp.set_edgecolor(accent_color)
        sp.set_linewidth(2.0 if accent_color == "#1B7F5C" else 1.0)

    sub = (
        f"F-F1={entry['fraud_f1']:.3f} | Rec={entry['fraud_recall']:.3f}\n"
        f"W-F1={entry['weighted_f1']:.3f} | Acc={entry['accuracy']:.3f}"
    )
    ax.set_title(f"{title}\n{sub}", fontsize=8.3, color=accent_color, pad=6)


def make_grid(groups, layout, suptitle, out_name, figsize):
    nrows = len(layout)
    ncols = len(layout[0][1])
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes_2d = np.atleast_2d(axes)

    for r in range(nrows):
        row_label, items = layout[r]
        for c, (grp_key, model_key, col_title, is_ours) in enumerate(items):
            ax = axes_2d[r, c]
            entry = groups[grp_key][model_key]
            accent = "#1B7F5C" if is_ours else ("#991B1B" if (entry["fraud_recall"] < 0.25 or entry["mcc"] < 0.15) else "#334155")
            _draw_cm(ax, entry, col_title, accent_color=accent)
            if c == 0:
                ax.set_ylabel(row_label, fontsize=9.2, fontweight="bold", color="#0B3B66", labelpad=8)
            else:
                ax.set_yticklabels([])

    fig.suptitle(suptitle, fontsize=11.8, fontweight="bold", color="#0B3B66", y=1.01)
    fig.text(
        0.5, -0.01,
        "Green border = Proposed FedGuard-XAI | Red border = Collapsed detector (Fraud Recall < 25% or MCC < 0.15)",
        ha="center", va="top", fontsize=8.0, style="italic", color="#475569",
    )
    fig.tight_layout(rect=[0, 0.01, 1, 0.96])
    out_path = FIG_DIR / out_name
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def main():
    with open(CM_JSON) as f:
        groups = json.load(f)["groups"]

    # Fig CM-1: Kaggle Ethereum IID & Non-IID alpha=0.1 (2x4)
    make_grid(
        groups,
        layout=[
            ("IID\n(C = 0.5, n = 1,969)", [
                ("kaggle_iid", "2NN-FedAvg-SGD", "Hasan: 2NN-FedAvg-SGD", False),
                ("kaggle_iid", "TabTF-FedAvg-Adam", "Hasan: TabTF-FedAvg-Adam", False),
                ("kaggle_iid", "FedGuard-XAI-Exact20", "Ours: FedGuard (Exact 20)", True),
                ("kaggle_iid", "FedGuard-XAI", "Ours: FedGuard-XAI (+Flags)", True),
            ]),
            ("Non-IID α = 0.1\n(C = 0.5, n = 1,969)", [
                ("kaggle_a01", "2NN-FedAvg-SGD", "Hasan: 2NN-FedAvg-SGD", False),
                ("kaggle_a01", "TabTF-FedAvg-Adam", "Hasan: TabTF-FedAvg-Adam", False),
                ("kaggle_a01", "FedGuard-XAI-Exact20", "Ours: FedGuard (Exact 20)", True),
                ("kaggle_a01", "FedGuard-XAI", "Ours: FedGuard-XAI (+Flags)", True),
            ]),
        ],
        suptitle="Confusion Matrices on Kaggle Ethereum: Baselines Collapse vs. FedGuard-XAI Catches Frauds",
        out_name="cm_fig1_kaggle_iid_noniid.png",
        figsize=(13.2, 6.9),
    )

    # Fig CM-2: Byzantine 30% Attacks (2x3)
    make_grid(
        groups,
        layout=[
            ("30% Sign-Flip\n(α = 0.1, C = 1.0)", [
                ("byz_sign_flip_30", "2NN-FedAvg", "Hasan: 2NN-FedAvg", False),
                ("byz_sign_flip_30", "FT-GRN-CoordMedian", "Defense: CoordMedian", False),
                ("byz_sign_flip_30", "FedGuard-TrustTrim", "Ours: FedGuard-TrustTrim", True),
            ]),
            ("30% Label-Flip\n(α = 0.1, C = 1.0)", [
                ("byz_label_flip_30", "2NN-FedAvg", "Hasan: 2NN-FedAvg", False),
                ("byz_label_flip_30", "FT-GRN-CoordMedian", "Defense: CoordMedian", False),
                ("byz_label_flip_30", "FedGuard-TrustTrim", "Ours: FedGuard-TrustTrim", True),
            ]),
        ],
        suptitle="Confusion Matrices Under 30% Byzantine & Sybil Poisoning Attacks (Kaggle Ethereum, n = 1,969)",
        out_name="cm_fig2_byzantine_attacks.png",
        figsize=(10.5, 6.8),
    )

    # Fig CM-3: Cross-Dataset FuseChain (2x3)
    make_grid(
        groups,
        layout=[
            ("FuseChain α = 0.1\n(C = 0.5, n = 7,055)", [
                ("fusechain_a01", "2NN-FedAvg-SGD", "Baseline: 2NN-FedAvg-SGD", False),
                ("fusechain_a01", "TabTF-FedProx", "Baseline: TabTF-FedProx", False),
                ("fusechain_a01", "FedGuard-XAI", "Ours: FedGuard-XAI", True),
            ]),
            ("FuseChain α = 0.01\n(C = 0.5, n = 7,055)", [
                ("fusechain_a001", "2NN-FedAvg-SGD", "Baseline: 2NN-FedAvg-SGD", False),
                ("fusechain_a001", "TabTF-FedProx", "Baseline: TabTF-FedProx", False),
                ("fusechain_a001", "FedGuard-XAI", "Ours: FedGuard-XAI", True),
            ]),
        ],
        suptitle="Confusion Matrices on FuseChain Cross-Dataset Benchmark (35,272 Addresses, Test n = 7,055)",
        out_name="cm_fig3_fusechain_cross_dataset.png",
        figsize=(10.5, 6.8),
    )


if __name__ == "__main__":
    main()

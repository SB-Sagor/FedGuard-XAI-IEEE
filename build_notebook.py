"""Build a live-executable, fully reproducible Jupyter Notebook for FedGuard-XAI."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NB_PATH = ROOT / "notebooks" / "FedGuard_XAI_Complete_Reproducible_Notebook.ipynb"


def md(text: str):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(keepends=True)}


cells = [
    md(
        "# FedGuard-XAI: Live Executable ML & Reproducible Research Notebook\n"
        "### Extension & Improvement Over Hasan et al. (2026), *Blockchain: Research and Applications* (DOI: `10.1016/j.bcra.2026.100511`)\n\n"
        "**Registered Kernel:** `Python 3.14 (FedGuard ML - da.env)` (`fedguard-ml`)\n\n"
        "This notebook runs **LIVE** end-to-end ML training, Confusion Matrix evaluation, Byzantine poisoning defense, "
        "and privacy-preserving `FedXAI-Consensus` explanations right inside this kernel, followed by the full multi-seed "
        "saved benchmark tables and all 11 publication figures."
    ),
    md("## 1. Environment & ML Kernel Health Check"),
    code(
        "import json, sys, platform\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import scipy, sklearn, torch, matplotlib, seaborn, pyarrow\n"
        "import matplotlib.pyplot as plt\n"
        "from sklearn.metrics import confusion_matrix\n"
        "from IPython.display import display, Image\n\n"
        "ROOT = Path('..').resolve()\n"
        "if str(ROOT) not in sys.path:\n"
        "    sys.path.insert(0, str(ROOT))\n"
        "torch.set_num_threads(1)\n\n"
        "print(f'Python     : {sys.version.split()[0]} ({sys.executable})')\n"
        "print(f'OS / Arch  : {platform.system()} {platform.machine()}')\n"
        "print(f'PyTorch    : {torch.__version__} | MPS available: {torch.backends.mps.is_available()}')\n"
        "print(f'NumPy      : {np.__version__} | Pandas: {pd.__version__} | PyArrow: {pyarrow.__version__}')\n"
        "print(f'Scikit-learn: {sklearn.__version__} | SciPy: {scipy.__version__}')\n"
        "print(f'Matplotlib : {matplotlib.__version__} | Seaborn: {seaborn.__version__}')\n"
        "print('Project Root:', ROOT)"
    ),
    md(
        "## 2. Live Dataset Loading & Forensic Audit\n"
        "Loads both real public Ethereum datasets (`transaction_dataset.csv` and `fusechain_address_level.parquet`) "
        "and verifies the **100.0% fraud ERC20 missingness artifact (829/829 rows)** and extreme heavy-tailed Ether scale."
    ),
    code(
        "from data.preprocessing import dataset_forensic_stats, load_ethereum_data, load_fusechain_data\n"
        "from data.partitioning import partition_dirichlet, describe_partitions\n\n"
        "forensic = dataset_forensic_stats()\n"
        "print('=== Kaggle Ethereum Forensic Audit ===')\n"
        "print(json.dumps(forensic, indent=2))\n\n"
        "X_tr_b, y_tr, X_te_b, y_te, feat_20 = load_ethereum_data('hasan_baseline', seed=42)\n"
        "X_tr_f, _, X_te_f, _, feat_22 = load_ethereum_data('fedguard_20', seed=42)\n"
        "X_tr_fc, y_tr_fc, X_te_fc, y_te_fc, fc_feats = load_fusechain_data(seed=42)\n"
        "print(f'\\nKaggle Ethereum (Hasan 20) : Train={X_tr_b.shape}, Test={X_te_b.shape}, Fraud={y_tr.mean()*100:.2f}%')\n"
        "print(f'Kaggle Ethereum (FG 20+2)  : Train={X_tr_f.shape}, Test={X_te_f.shape}')\n"
        "print(f'FuseChain (35,272 addrs)   : Train={X_tr_fc.shape}, Test={X_te_fc.shape}, Scam={y_tr_fc.mean()*100:.2f}%')\n\n"
        "parts_01 = partition_dirichlet(y_tr, num_clients=20, alpha=0.1, min_samples=12, seed=42)\n"
        "print('\\nDirichlet α=0.1 Partition (20 clients):', describe_partitions(y_tr, parts_01))"
    ),
    md(
        "## 3. LIVE Federated Training Test (`α = 0.1, C = 0.5`, 40 Rounds)\n"
        "Trains **Hasan et al. `2NN-FedAvg-SGD`** vs. our **`FedGuard-XAI`** live in this kernel, compares exact "
        "`TN / FP / FN / TP` Confusion Matrices, and plots live learning curves + heatmaps inline."
    ),
    code(
        "from federated.algorithms import run_federated_experiment\n\n"
        "res_base, model_base, probs_base = run_federated_experiment(\n"
        "    X_tr_b, y_tr, X_te_b, y_te, parts_01,\n"
        "    model_name='2nn', algorithm='fedavg', local_opt='sgd',\n"
        "    rounds=40, lr=0.01, participation_rate=0.5, seed=42, log_curve_every=4, return_model=True,\n"
        ")\n"
        "res_fg, model_fg, probs_fg = run_federated_experiment(\n"
        "    X_tr_f, y_tr, X_te_f, y_te, parts_01,\n"
        "    model_name='ft_grn', algorithm='fedguard', local_opt='sgd',\n"
        "    rounds=40, lr=0.05, participation_rate=0.5, prox_mu=0.02, focal_tau=0.55,\n"
        "    absent_scale=0.55, seed=42, log_curve_every=4, return_model=True,\n"
        ")\n\n"
        "live_df = pd.DataFrame([\n"
        "    {'Model': 'Hasan 2NN-FedAvg-SGD', 'Acc': res_base['accuracy'], 'Fraud F1': res_base['fraud_f1'],\n"
        "     'W-F1*': res_base['weighted_f1'], 'PR-AUC': res_base['pr_auc'], 'MCC': res_base['mcc'],\n"
        "     'Params': res_base['params'], 'Time (s)': res_base['train_time_sec']},\n"
        "    {'Model': 'FedGuard-XAI (Ours)', 'Acc': res_fg['accuracy'], 'Fraud F1': res_fg['fraud_f1'],\n"
        "     'W-F1*': res_fg['weighted_f1'], 'PR-AUC': res_fg['pr_auc'], 'MCC': res_fg['mcc'],\n"
        "     'Params': res_fg['params'], 'Time (s)': res_fg['train_time_sec']},\n"
        "]).round(4)\n"
        "print('=== LIVE 40-Round Non-IID (α=0.1, C=0.5) Comparison ===')\n"
        "display(live_df)\n\n"
        "cm_b = confusion_matrix(y_te, (probs_base >= 0.5).astype(int))\n"
        "cm_f = confusion_matrix(y_te, (probs_fg >= 0.5).astype(int))\n"
        "fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))\n"
        "for ax, cm, ttl in [(axes[0], cm_b, f'Hasan 2NN-SGD\\nF1={res_base[\"fraud_f1\"]:.3f}, Rec={res_base[\"fraud_recall\"]:.3f}'),\n"
        "                    (axes[1], cm_f, f'FedGuard-XAI (Ours)\\nF1={res_fg[\"fraud_f1\"]:.3f}, Rec={res_fg[\"fraud_recall\"]:.3f}')]:\n"
        "    im = ax.imshow(cm / cm.sum(axis=1, keepdims=True), cmap='Blues', vmin=0, vmax=1)\n"
        "    for r in range(2):\n"
        "        for c in range(2):\n"
        "            val = cm[r, c]\n"
        "            frac = val / cm[r].sum()\n"
        "            ax.text(c, r, f'{val}\\n({frac*100:.1f}%)', ha='center', va='center',\n"
        "                    color='white' if frac > 0.55 else '#0F172A', fontweight='bold', fontsize=9)\n"
        "    ax.set_xticks([0, 1]); ax.set_xticklabels(['Pred Normal', 'Pred Fraud'])\n"
        "    ax.set_yticks([0, 1]); ax.set_yticklabels(['Actual Normal', 'Actual Fraud'])\n"
        "    ax.set_title(ttl, fontweight='bold')\n"
        "axes[2].plot(res_base['curves']['rounds'], res_base['curves']['fraud_f1'], 'o--', color='#D95F02', label='Hasan 2NN-SGD')\n"
        "axes[2].plot(res_fg['curves']['rounds'], res_fg['curves']['fraud_f1'], 's-', color='#0B5FA5', label='FedGuard-XAI (Ours)')\n"
        "axes[2].set_title('Live Fraud F1 Convergence', fontweight='bold')\n"
        "axes[2].set_xlabel('Communication Round'); axes[2].set_ylabel('Fraud F1')\n"
        "axes[2].set_ylim(-0.05, 1.05); axes[2].grid(alpha=0.3, ls='--'); axes[2].legend()\n"
        "plt.tight_layout(); plt.show()"
    ),
    md(
        "## 4. LIVE 30% Sign-Flip Byzantine Attack Test (`α = 0.1, C = 1.0`, 40 Rounds)\n"
        "Simulates 6 out of 20 malicious Sybil clients sending `-3 × Δ_k` poisoned updates every round."
    ),
    code(
        "atk_base, _, atk_pb = run_federated_experiment(\n"
        "    X_tr_b, y_tr, X_te_b, y_te, parts_01,\n"
        "    model_name='2nn', algorithm='fedavg', local_opt='sgd',\n"
        "    rounds=40, lr=0.01, participation_rate=1.0,\n"
        "    malicious_frac=0.3, attack_type='sign_flip', seed=42, log_curve_every=10, return_model=True,\n"
        ")\n"
        "atk_fg, _, atk_pf = run_federated_experiment(\n"
        "    X_tr_f, y_tr, X_te_f, y_te, parts_01,\n"
        "    model_name='ft_grn', algorithm='fedguard', local_opt='sgd',\n"
        "    rounds=40, lr=0.05, participation_rate=1.0, prox_mu=0.02, focal_tau=0.55,\n"
        "    absent_scale=0.55, malicious_frac=0.3, attack_type='sign_flip', seed=42, log_curve_every=10, return_model=True,\n"
        ")\n"
        "atk_df = pd.DataFrame([\n"
        "    {'Under 30% Sign-Flip': '2NN-FedAvg (No Defense)', 'Acc': atk_base['accuracy'],\n"
        "     'Fraud F1': atk_base['fraud_f1'], 'PR-AUC': atk_base['pr_auc'], 'MCC': atk_base['mcc']},\n"
        "    {'Under 30% Sign-Flip': 'FedGuard-TrustTrim (Ours)', 'Acc': atk_fg['accuracy'],\n"
        "     'Fraud F1': atk_fg['fraud_f1'], 'PR-AUC': atk_fg['pr_auc'], 'MCC': atk_fg['mcc']},\n"
        "]).round(4)\n"
        "print('=== LIVE 30% Sign-Flip Poisoning Test ===')\n"
        "display(atk_df)\n"
        "print('2NN-FedAvg CM (TN,FP,FN,TP):', confusion_matrix(y_te, (atk_pb >= 0.5).astype(int)).ravel().tolist())\n"
        "print('TrustTrim  CM (TN,FP,FN,TP):', confusion_matrix(y_te, (atk_pf >= 0.5).astype(int)).ravel().tolist())"
    ),
    md(
        "## 5. LIVE Privacy-Preserving `FedXAI-Consensus` Explanation\n"
        "Computes local on-device Intrinsic GFA + `|Integrated Gradients|` summaries with DP noise on the live model trained in Section 3."
    ),
    code(
        "from xai.fed_xai import compute_fedxai_consensus, local_shapley_mc\n\n"
        "baseline_vec = np.median(X_tr_f, axis=0).astype(np.float32)\n"
        "cons, gfa_g, ig_g = compute_fedxai_consensus(\n"
        "    model_fg, X_tr_f, parts_01, baseline_vec, max_per_client=20, seed=42, dp_noise_scale=0.005\n"
        ")\n"
        "order = np.argsort(-cons)[:10][::-1]\n"
        "fig, ax = plt.subplots(figsize=(8.5, 4.0))\n"
        "ax.barh([feat_22[j] for j in order], cons[order], color='#0B5FA5')\n"
        "ax.set_title('LIVE Top-10 Privacy-Preserving FedXAI-Consensus Features (α=0.1)', fontweight='bold')\n"
        "ax.set_xlabel('Normalized DP Attribution Weight')\n"
        "ax.grid(axis='x', alpha=0.3, ls='--')\n"
        "plt.tight_layout(); plt.show()\n\n"
        "fraud_idx = int(np.where((y_te == 1) & (probs_fg > 0.85))[0][0])\n"
        "sv, prob_i = local_shapley_mc(model_fg, X_te_f[fraud_idx], baseline_vec, n_permutations=60, seed=42)\n"
        "top_loc = np.argsort(-np.abs(sv))[:5]\n"
        "print(f'Sample Fraud Account Test ID #{fraud_idx} | P(Fraud) = {prob_i:.4f}')\n"
        "for j in top_loc:\n"
        "    print(f'  {feat_22[j]:35s}: Shapley = {sv[j]:+.4f}')"
    ),
    md("## 6. Full Multi-Seed Saved Benchmark Results (`outputs/all_results.json`)"),
    code(
        "with open(ROOT / 'outputs' / 'all_results.json') as f:\n"
        "    RES = json.load(f)\n"
        "print(f'Loaded full 7-suite results | Total multi-seed runtime: {RES[\"metadata\"][\"total_runtime_sec\"]/60:.2f} min')\n\n"
        "print('\\n--- Exp 1: Main Benchmark (C=0.5, 5-seed mean) ---')\n"
        "df1 = pd.read_csv(ROOT / 'outputs' / 'table_exp1_main_benchmark.csv')\n"
        "display(df1[df1['participation'] == 'C=0.5'][['regime','method','acc_mean','fraud_f1_mean','weighted_f1_mean','pr_auc_mean','mcc_mean','comm_mb']].round(4))\n\n"
        "print('--- Exp 3: Ablation Study (5-seed mean) ---')\n"
        "display(pd.read_csv(ROOT / 'outputs' / 'table_exp3_ablation.csv').round(4))\n\n"
        "print('--- Exp 4: Byzantine Robustness (3-seed mean) ---')\n"
        "display(pd.read_csv(ROOT / 'outputs' / 'table_exp4_byzantine.csv').round(4))\n\n"
        "print('--- Exp 5: Calibrated RDP Differential Privacy (clip=0.07, δ=1e-4) ---')\n"
        "display(pd.read_csv(ROOT / 'outputs' / 'table_exp5_dp_tradeoff.csv').round(4))\n\n"
        "print('--- Exp 6: FuseChain Cross-Dataset (35,272 addresses) ---')\n"
        "display(pd.read_csv(ROOT / 'outputs' / 'table_exp6_fusechain.csv').round(4))"
    ),
    md("## 7. Saved Exact Confusion Matrices & Key Publication Figures"),
    code(
        "for name in ['cm_fig1_kaggle_iid_noniid.png', 'cm_fig2_byzantine_attacks.png', 'cm_fig3_fusechain_cross_dataset.png',\n"
        "             'fig1_architecture.png', 'fig4_ablation_and_efficiency.png', 'fig5_byzantine_and_dp.png', 'fig7_fedxai_global_faithfulness.png']:\n"
        "    p = ROOT / 'outputs' / 'figures' / name\n"
        "    if p.exists():\n"
        "        print(name)\n"
        "        display(Image(filename=str(p), width=860))"
    ),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3.14 (FedGuard ML - da.env)",
            "language": "python",
            "name": "fedguard-ml",
        },
        "language_info": {
            "name": "python",
            "version": "3.14",
        },
        "vscode": {
            "interpreter": {
                "hash": "09bd2385f1d4e2bc97a6533c92217aa4d7e7115468844f0c51934fee1adc1ef3"
            }
        },
    },
    "cells": cells,
}

NB_PATH.parent.mkdir(parents=True, exist_ok=True)
with open(NB_PATH, "w") as f:
    json.dump(nb, f, indent=2)
print(f"Wrote live-executable notebook: {NB_PATH} ({len(cells)} cells)")

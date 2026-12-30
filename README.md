# FedGuard-XAI: Drift-Resilient, Byzantine-Robust, and Faithfully Explainable Federated Learning for Fraud Detection in Non-IID Blockchain Transactions

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![IEEE Manuscript](https://img.shields.io/badge/Target-IEEE%20Access%20%2F%20TIFS%20%2F%20TDSC-0B3B66)](#citation)
[![Datasets](https://img.shields.io/badge/Datasets-45%2C113%20Ethereum%20Accounts-1B7F5C)](#datasets)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](#license)

A complete forensic audit, empirical reproduction, and novel IEEE-ready framework (**`FedGuard-XAI`**) extending and rigorously improving upon:

> **Base Paper:** Mahmudul Hasan, Md Raihanul Islam Tomal, and Md Palash Uddin, *"Interpretable Federated Learning for Fraud Detection in Non-IID Blockchain Transactions,"* **Blockchain: Research and Applications** (Elsevier, 2026), DOI: [`10.1016/j.bcra.2026.100511`](https://doi.org/10.1016/j.bcra.2026.100511).

![FedGuard-XAI Architecture](outputs/figures/fig1_architecture.png)

---

## 🏆 Master Side-by-Side Comparison Table (Base Paper vs. Nahiyan01 vs. `FedGuard-XAI`)

> Quick single-glance scoreboard showing **Algorithm**, **`α`**, **Rounds**, **Exact Scores (%)**, **`+%` Improvement**, and **Best-of-Both Winner** across our team's independent analyses ([Nahiyan01](https://github.com/Nahiyan01/Blockchain-Transaction-Fraud-Detection-via-non-IID-data) + [SB-Sagor](https://github.com/SB-Sagor/FedGuard-XAI-IEEE)). Full 3-column Word report: [`docs/04_ThreeWay_Comparison_BasePaper_vs_Nahiyan_vs_FedGuardXAI.docx`](docs/04_ThreeWay_Comparison_BasePaper_vs_Nahiyan_vs_FedGuardXAI.docx).

| Scenario / Setting | `α` / `C` / Rounds | **Base Paper** *(Hasan 2026)* | **Nahiyan01** *(Team Member)* | **`FedGuard-XAI`** *(SB-Sagor, Ours)* | Improvement vs. Base | 🏆 Winner (Best-of-Both) |
|---|---|---|---|---|---|---|
| **Kaggle Full — IID** | `IID`, `C=0.5`, `80 CR` | `2NN-SGD`: F1=`0.0%`<br>`TabTF-Adam`: F1=`80.7%` | Not primary focus | **`FT-GRN`: F1=`96.0%`, PR=`99.5%`, Acc=`98.2%`** | **`+15.3 pp`** vs TabTF<br>**`+96.0 pp`** vs 2NN-SGD | **Ours (`FedGuard-XAI`)** |
| **Kaggle Full — Low Skew** | `α=1.0`, `C=0.5`, `90 CR` | `2NN-SGD`: F1=`0.3%`<br>`TabTF-Adam`: F1=`65.5%` | `2NN-SCAFFOLD` (38f, `C=1`): `94.3%` | **`FT-GRN`: F1=`95.7%`, PR=`99.4%`, Acc=`98.1%`** | **`+30.3 pp`** vs TabTF<br>**`+95.5 pp`** vs 2NN-SGD | **Ours (`FedGuard-XAI`)** |
| **Kaggle Full — Mod Skew** | `α=0.1`, `C=0.5`, `100 CR` | `2NN-SGD`: F1=`11.5%`<br>`TabTF-Adam`: F1=`27.6%` | `2NN-SCAFFOLD` (38f, `C=1`): `94.8%` | **`FT-GRN`: F1=`87.5%`, PR=`95.4%`**<br>*(Full42: `90.0%`)* | **`+60.0 to +76.0 pp`** F1 | **Both** *(Nahiyan `C=1` / Ours `C=0.5`)* |
| **Kaggle `drop-829` Oracle** | Centralized, `40f` | Not reported | `XGBoost`: **`F1=94.9±0.3%`** | **`XGBoost`: `F1=98.3±0.4%, PR=99.8%`** | Ceiling reference | **Joint (`signed-log1p` XGB)** |
| **Kaggle `drop-829` Low Skew** | `α=1.0`, `C=1.0`, `160 CR` | Not evaluated *(leaky)* | `2NN-SCAF` (500 CR): `91.8%` | **`FT-GRN-FedAvg`: F1=`96.2%`, PR=`99.5%`** | **`+4.4 pp`** vs Nahiyan | **Ours (`FT-GRN-FedAvg`)** |
| **Kaggle `drop-829` Mod Skew** | `α=0.1`, `C=1.0`, `160 CR` | Not evaluated *(leaky)* | `2NN-SCAF` (500 CR): `91.4%` | **`FT-GRN-FedAvg`: F1=`95.5%`, PR=`99.2%`** | **`+4.1 pp`** vs Nahiyan | **Ours (`FT-GRN-FedAvg`)** |
| **Kaggle `drop-829` Extreme** | `α=0.01`, `C=1.0`, `160–500 CR` | Not evaluated *(leaky)* | **`2NN-SCAF` (500 CR): `91.0%`**<br>*(160 CR repro: `89.0±1.3%`)* | `FT-GRN-FedAvg`: `84.4%` *(**`PR=98.0%, ROC=99.5%`**)* | **`+23.2 pp`** vs `2NN-FedAvg` | **Nahiyan (`2NN-SCAFFOLD` F1)**<br>*(Ours wins PR/ROC)* |
| **30% Sign-Flip Poisoning** | `α=0.1`, `C=1.0`, `80 CR` | `2NN-FedAvg`: `12.1%` (`MCC=0.00`) | Not tested | **`TrustTrim` (w/ CV): `F1=84.5%, MCC=0.81`** | **`+72.5 pp`** F1 | **Ours (`FedGuard-TrustTrim`)** |
| **30% Label-Flip Sybil** | `α=0.1`, `C=1.0`, `80 CR` | `2NN-FedAvg`: `12.3%` (`MCC=-0.01`) | Not tested | **`TrustTrim` (w/ CV): `F1=84.8%, MCC=0.81`** | **`+72.6 pp`** F1 *(+37 vs CoordMed)* | **Ours (`FedGuard-TrustTrim`)** |
| **Formal `(ε, δ=10⁻⁴)`-DP** | `α=0.1`, `C=1.0`, `50 CR` | None (`ε = ∞`) | None (`ε = ∞`) | **`clip=0.07`: `ε=10 → 56.1%`, `ε=5 → 47.4%`** | Formal RDP guarantee | **Ours (`RDP-DP`)** |
| **FuseChain (`35,272` addrs)** | `α=0.1 / 0.01`, `C=0.5` | Not evaluated | Not evaluated | **`α=0.1: 67.6%` \| `α=0.01: 56.1%`** | **`+22.3 to +55.7 pp`** F1 | **Ours (Multi-Dataset)** |
| **Privacy-Preserving XAI** | Global + Local | Centralized RF Gini (`DelAUC=0.762`) | Centralized SHAP (`ρ=0.67`) | **On-device `GFA`: `DelAUC=0.741, Comp=+56.4%, ρ=0.752`** | Zero raw data + faithful | **Ours (`FedXAI-Consensus`)** |

![3-Way Team Comparison: Hasan vs Nahiyan01 vs FedGuard-XAI](outputs/figures/fig9_threeway_drop829_comparison.png)

> **Key `Exp 8` Discovery (Why Both Matter):** Under leak-free `drop-829` (`9,012` clean accounts, `40` features), our **`FT-GRN-FedAvg`** beats `2NN-SCAFFOLD` on `α=1.0` (`96.2%` vs `89.2%`) and `α=0.1` (`95.5%` vs `92.4%`, `PR=99.2%` — within `2.8 pp` of Centralized XGBoost `98.3%`!). At extreme `α=0.01` (`18/20` single-class), Nahiyan's **`2NN-SCAFFOLD`** wins F1 stability (`89.0±1.3%`, `500 CR: 91.0%`), while **`FT-GRN-FedAvg`** achieves the best ranking (`PR=98.0%, ROC=99.5%`). Crucially, under 30% Sign-Flip poisoning on `drop-829` without control variates (`Exp 8`), `TrustTrim-NoCV` dropped to `26.8%` — whereas **with CV (`Exp 4`) `FedGuard-TrustTrim` hit `84.5%`**, proving control variates and `TrustTrim` are synergistic under adversarial skew!

---

## 📌 Table of Contents
1. [Forensic Audit of Hasan et al. (2026) — 7 Proven Flaws](#-forensic-audit-of-hasan-et-al-2026--7-proven-flaws)
2. [Our 4 Novel IEEE Contributions](#-our-4-novel-ieee-contributions)
3. [What We Changed (Exact Page-by-Page & Hyperparameter Mapping)](#-what-we-changed-exact-page-by-page--hyperparameter-mapping)
4. [Verified Experimental Results (All 7 Suites)](#-verified-experimental-results-all-7-suites)
5. [Exact Confusion Matrices (Visual Proof of Fraud Detection Gain)](#-exact-confusion-matrices-visual-proof-of-fraud-detection-gain)
6. [How Each Improvement Happened (Ablation & Leakage Proof)](#-how-each-improvement-happened-ablation--leakage-proof)
7. [Honest Trade-offs & Limitations](#-honest-trade-offs--limitations)
8. [Repository Structure & Deliverables](#-repository-structure--deliverables)
9. [How to Setup & Run Everything Step-by-Step](#-how-to-setup--run-everything-step-by-step)
10. [Citation](#-citation)

---

## 🔬 Forensic Audit of Hasan et al. (2026) — 7 Proven Flaws

Through a line-by-line audit (Pages 1–19) and exact reproduction of `Simple2NN`, `TabTF`, and `FedAvg` on the public Kaggle Ethereum dataset, we uncovered **seven critical flaws**:

| # | Flaw / Research Gap | Exact Base Paper Location | Forensic Evidence |
|---|---|---|---|
| **1** | **Weighted-Metric Collapse (0% Fraud Recall Hidden)** | Sec. 3.7 & Tables 1–4 *(Paper pp. 8, 10–11 / PDF pp. 9, 11–12)* | `Accuracy ≡ Recall` to 4 decimals in nearly every row. In Table 2 (`TabTF-Adam, C=0.5`): `Acc=0.7831`, `Rec=0.7831`, `Prec=0.6133 = (0.7831)²`, `F1=0.6879` — mathematically proving `average='weighted'` masked an **all-majority collapse (0% fraud recall)**! |
| **2** | **No True Non-IID Drift Optimization** | Abstract & Sec. 3.4 *(Paper pp. 2, 7 / PDF pp. 3, 8)* | Claims *"federated optimization strategies specifically designed for non-IID"*, yet implements only vanilla 2017 **`FedAvg`** (`SGD/Adam/AdaGrad`) with no drift correction or imbalance loss. |
| **3** | **100%-Fraud Missingness Artifact & Pre-Split Leakage** | Sec. 3.2 *(Paper p. 6 / PDF p. 7)* | Global mean/mode imputation **before** train/test split leaks test statistics. In raw `transaction_dataset.csv`, **ALL `829 / 829` (100.0%)** missing-ERC20 rows are **`FLAG=1` (Fraud)** (vs. `14.98%` otherwise). Heavy-tailed Ether reaches **`1.12 × 10¹¹`**. Exp 2 proves pre-split leakage inflates `2NN-SGD` F1 by **`+68.7 pp`**! |
| **4** | **No Formal Privacy Guarantee** | Sec. 1 & 3.4 *(Paper pp. 2–7 / PDF pp. 3–8)* | Claims *"privacy-preserving"* solely because raw rows stay local, with **zero Differential Privacy (`ε = ∞`)** against gradient inversion or membership inference. |
| **5** | **Zero Byzantine / Sybil Robustness** | Sec. 1 *(Paper p. 2 / PDF p. 3)* | Explicitly motivates Sybil and malicious blockchain actors, yet evaluates **0 adversarial clients**. Under 30% sign-flip/label-flip attacks, vanilla `FedAvg` collapses (`MCC ≈ 0.00`). |
| **6** | **Centralized Unfaithful XAI** | Sec. 3.6 & Fig. 5 *(Paper pp. 8, 13–16 / PDF pp. 9, 14–17)* | Uses centralized Random Forest Gini (**not the FL model!**) and server-side Shapash/LIME, violating strict FL privacy, with **zero faithfulness (`Deletion/Insertion AUC`) or stability metrics**. |
| **7** | **Single Small Dataset & Manuscript Defects** | Highlights, Sec. 4.2, Table 4 *(PDF pp. 2, 10, 12)* | Only `9,841` rows, no ablation, no communication cost (MB), no `p`-values. Contains `"over 99offers"` LaTeX `%` bug (PDF p. 2) and Sec. 4.2 text reporting `2NN-Adam` accuracy as `0.8878` when Table 1 shows `0.9914`. |

---

## 🚀 Our 4 Novel IEEE Contributions

1. **Forensic Audit & Honest Imbalance-Aware Protocol:** Mathematical proof of weighted-metric collapse, exposure of the `829/829` ERC20 missingness artifact and pre-split leakage delta, and standardized reporting of **Minority Fraud F1, Precision, Recall, PR-AUC, ROC-AUC, MCC, FPR@95%TPR, Confusion Matrices, Comm MB, and paired t-test / Wilcoxon `p`-values**.
2. **Leakage-Free Heavy-Tail Prep + Compact `FT-GRN` Architecture:** Train-fold median imputation + `signed-log1p` compression + `RobustScaler` + frequency encoding (evaluated **both with and without** explicit missingness flags: `FedGuard-XAI` vs. `FedGuard-XAI-Exact20`), paired with our **`40,756`-parameter Feature-Tokenized Gated Residual Network (`FT-GRN`)** featuring **Intrinsic Gated Feature Attention (`GFA`)** — **79.8% smaller / less bandwidth** and **52.8% faster** than `TabTF` (`202,114` params).
3. **`FedLA-Prox` + `TrustTrim` Byzantine Defense + Calibrated RDP-DP:** Combines smoothed Logit-Adjusted Focal Loss, FedRS-inspired absent-class logit dampening, proximal anchoring, gradient clipping, cosine LR decay, and server momentum (`FedAvgM`) with **`TrustTrim`** cosine-median robust aggregation (surviving 30% Sign-Flip & Label-Flip poisoning) and analytical Poisson-subsampled Gaussian **Rényi Differential Privacy (RDP)** accounting (`δ = 10⁻⁴`, empirically calibrated `clip = 0.07`).
4. **Privacy-Preserving `FedXAI-Consensus` & Multi-Dataset Proof:** Clients compute local `GFA` + `|Integrated Gradients|` on private data and share only DP-noised 1D attribution summaries (`22` floats — **zero raw data shared**), quantitatively audited via **Deletion AUC, Insertion AUC, Comprehensiveness@5, Sufficiency@5, and cross-`α` Spearman `ρ` / Top-5 Jaccard stability** across **2 independent public Ethereum benchmarks (`45,113` total accounts)**.

---

## 🔄 What We Changed (Exact Page-by-Page & Hyperparameter Mapping)

### A. Component-Level Changes vs. Base Paper

| Base Paper Section (Paper / PDF Page) | Hasan et al. (2026) Baseline | **`FedGuard-XAI` (Ours)** | Key Gain |
|---|---|---|---|
| Sec. 3.2 *(p. 6 / PDF p. 7)* — Preprocessing | Global pre-split mean/mode impute, ordinal factorize, raw `StandardScaler` | Split FIRST → train-fold median impute, freq encoding, `signed-log1p`, `RobustScaler`, clip `[-10, 10]` | **`+67.7 pp` Fraud F1** alone (`V0 → V1`, `α=0.1`) |
| Sec. 3.5 *(p. 7 / PDF p. 8)* — Model | `2NN` (`1.5K` params) OR `TabTF` (`202K` params, `790 KB`) | **`FT-GRN`** (`40.8K` params, `159 KB`): Tokenizer + Intrinsic `GFA` + 2× `GLU-LayerNorm-Residual` | **`+11.3 pp` F1** (`V1 → V2`), **79.8% less bandwidth**, **2.1× faster** |
| Sec. 3.4 *(p. 7 / PDF p. 8)* — FL Optimizer | Vanilla `FedAvg` + Cross-Entropy | **`FedLA-Prox`**: Logit-Adjusted Focal + Absent-Class Guard + Proximal `μ` + Grad Clip + Server Momentum | Eliminates loss explosions (`>25` in Fig. 4d) & collapse |
| Sec. 1 & 3.4 *(pp. 2, 7)* — Security | None (raw weighted average) | **`TrustTrim`**: `2×med` norm clip + cosine trust `s_k = max(0, cos)` + `√n_k` weight + `25%` trimmed mean | **`+72.5 pp` F1** under 30% Sign-Flip & Label-Flip |
| Sec. 1 & 3.4 *(pp. 2–7)* — Privacy | None (`ε = ∞`) | **Analytical RDP-DP** (`δ = 10⁻⁴`, empirical `clip = 0.07`) | Provable privacy–utility curve |
| Sec. 3.6 *(p. 8 / PDF p. 9)* — XAI | Centralized RF Gini + Shapash/LIME | On-client **`FedXAI-Consensus`** (`GFA` + `\|IG\|`, DP summary) + quantitative faithfulness | **`+56.4%` Comp@5**, lower DelAUC, `ρ = 0.752` stability |
| Sec. 3.7 *(p. 8 / PDF p. 9)* — Evaluation | Weighted metrics on 1 dataset (`9,841` rows) | Minority Fraud F1, PR-AUC, MCC, Confusion Matrices, `p`-values, Ablation + **FuseChain (`35,272` rows)** | Proves true detection & cross-dataset generalization |

### B. Experimental Protocol & Hyperparameter Comparison (100% Fair Setup)

| Setting | Hasan et al. (2026) | **`FedGuard-XAI` (Ours)** | Notes |
|---|---|---|---|
| Clients (`K`) | `20` | **`20` (same)** | Identical federation size |
| Heterogeneity (`α`) | IID, `α ∈ {1.0, 0.1, 0.01}` | **IID, `α ∈ {1.0, 0.1, 0.01}` (same)** | At `α=0.01`, `18/20` clients are single-class! |
| Participation (`C`) | `C = 0.5` (50%) & `C = 1.0` (100%) | **`C = 0.5` & `C = 1.0` (same)** | Identical sampling protocol |
| Batch Size & Local Epochs (`E`) | `64` / `2` | **`64` / `2` (same)** | Identical local compute budget |
| Communication Rounds (CRs) | `200` (IID), `500` (Non-IID) | **`80` (IID), `90–110` (Non-IID)** *(FuseChain: `45–65`)* | **2.5×–4.5× fewer rounds** to converge! |
| Learning Rate (`η`) | Fixed `0.01` | Baselines: `0.01`; `FedGuard-XAI`: `0.05` + **Cosine Decay** | Prevents Adam instability & speeds SGD |
| New Algorithm Params | — | `prox_mu=0.02`, `focal_tau=0.55`, `focal_gamma=1.5`, `absent_scale=0.55`, `server_momentum=0.5`, `grad_clip=1.0`, `trim_beta=0.10`, `dp_clip=0.07` | Empirically justified (`dp_clip` = median `‖Δ_k‖₂ = 0.0699`) |
| Seeds & Statistics | 5 runs (no test) | **5 seeds** (`Exp 1, 3`) + **paired t-test & Wilcoxon `p`-values** (`3` seeds on `Exp 2, 4, 5, 6`) | Full statistical rigor |

---

## 📊 Verified Experimental Results (All 7 Suites)

### 1. Main Benchmark — Kaggle Ethereum (`C = 0.5`, Partial Participation, 5-Seed Mean)

| Regime | `2NN-FedAvg-SGD` *(Hasan)* | `2NN-FedAvg-Adam` *(Hasan)* | `TabTF-FedAvg-Adam` *(Hasan)* | `TabTF-FedProx` | **`FedGuard-XAI-Exact20`** *(Exact 20, No Flags)* | **`FedGuard-XAI`** *(20 + 2 Flags)* | Gain vs. `2NN-SGD` (`p`-val) |
|---|---|---|---|---|---|---|---|
| **IID** (`F1 / PR / MCC`) | `0.000 / 0.734 / 0.000` | `0.915 / 0.931 / 0.891` | `0.807 / 0.800 / 0.766` | `0.847 / 0.911 / 0.811` | **`0.943 / 0.990 / 0.927`** | **`0.960 / 0.995 / 0.949`** | **`+96.0 pp`** (`4.56e-10`) |
| **`α = 1.0`** (`F1 / PR / MCC`) | `0.003 / 0.734 / 0.013` | `0.908 / 0.927 / 0.885` | `0.655 / 0.810 / 0.636` | `0.760 / 0.920 / 0.730` | **`0.935 / 0.989 / 0.916`** | **`0.957 / 0.994 / 0.945`** | **`+95.5 pp`** (`9.44e-10`) |
| **`α = 0.1`** (`F1 / PR / MCC`) | `0.115 / 0.723 / 0.116` | `0.471 / 0.708 / 0.425` | `0.276 / 0.603 / 0.268` | `0.397 / 0.840 / 0.405` | **`0.849 / 0.931 / 0.809`** | **`0.875 / 0.954 / 0.843`** | **`+76.0 pp`** (`3.58e-03`) |
| **`α = 0.01`** (`F1 / PR / MCC`) | `0.220 / 0.713 / 0.199` | `0.197 / 0.552 / 0.113` | `0.000 / 0.308 / 0.000` | `0.175 / 0.541 / 0.178` | **`0.467 / 0.775 / 0.452`** | **`0.415 / 0.759 / 0.387`** | **`+19.5–24.7 pp`** (`0.391`*) |

> *Under full participation (`C = 1.0, α = 0.01`), `FedGuard-XAI-Exact20` achieves **`F1 = 0.539 / PR = 0.799`** while `2NN-Adam`, `TabTF-Adam`, and `TabTF-FedProx` ALL collapse to **`F1 = 0.000`**! (`*`High variance across 5 seeds at `α=0.01` occurs because `18/20` clients hold only one class.)*

### 2. Byzantine Poisoning (Exp 4, `α=0.1, C=1.0`, 30% Malicious) & Calibrated RDP-DP (Exp 5, `clip=0.07, δ=10⁻⁴`)

| Stress Test | Baseline | Strong Baseline | **`FedGuard-XAI`** | Percentage Gain |
|---|---|---|---|---|
| **30% Sign-Flip** | `2NN-FedAvg`: F1=`12.09%`, PR=`38.23%`, MCC=`0.000` | `CoordMedian`: F1=`79.45%`, PR=`86.03%`, MCC=`0.739` | **`TrustTrim`: F1=`84.54%`, PR=`94.21%`, MCC=`0.805`** | **`+72.5 pp`** vs FedAvg, **`+5.1 pp`** vs CoordMedian |
| **30% Label-Flip** | `2NN-FedAvg`: F1=`12.29%`, PR=`40.56%`, MCC=`-0.010` | `CoordMedian`: F1=`47.83%`, PR=`51.59%`, MCC=`0.266` | **`TrustTrim`: F1=`84.84%`, PR=`95.38%`, MCC=`0.808`** | **`+72.6 pp`** vs FedAvg, **`+37.0 pp`** vs CoordMedian |
| **RDP-DP (`ε = ∞ → 1`)** | None (`ε = ∞`) | — | `∞`: **`84.91%`** → `ε=10`: **`56.07%`** (`PR=65.4%`) → `ε=5`: **`47.42%`** → `ε=2`: `17.35%` → `ε=1`: `18.35%` | Monotonic formal privacy curve |

![Byzantine Robustness and RDP Privacy-Utility Trade-off](outputs/figures/fig5_byzantine_and_dp.png)

### 3. Cross-Dataset Generalization — FuseChain (`35,272` Addresses, 31 Features, Exp 6)

| Regime | `2NN-FedAvg-SGD` | `2NN-FedAvg-Adam` | `TabTF-FedProx` | **`FedGuard-XAI`** | Scam F1 Gain |
|---|---|---|---|---|---|
| **IID** (`F1 / PR / MCC`) | `0.720 / 0.799 / 0.691` | `0.818 / 0.889 / 0.788` | `0.788 / 0.862 / 0.757` | `0.754 / 0.888 / 0.709` | Balanced IID trade-off (identical PR-AUC!) |
| **`α = 0.1`** (`F1 / PR / MCC`) | `0.454 / 0.806 / 0.501` | `0.349 / 0.714 / 0.378` | `0.366 / 0.844 / 0.433` | **`0.676 / 0.832 / 0.621`** | **`+22.3 pp` (+49.1% rel)** vs 2NN-SGD |
| **`α = 0.01`** (`F1 / PR / MCC`) | `0.141 / 0.777 / 0.220` | `0.000 / 0.350 / 0.000` | `0.004 / 0.795 / 0.024` | **`0.561 / 0.651 / 0.511`** | **`+42.0 pp`** vs 2NN-SGD, **`+55.7 pp`** vs TabTF |

### 4. Efficiency & Privacy-Preserving `FedXAI-Consensus` Faithfulness (Exp 7)

| Metric | Baseline (`TabTF` / `RF Gini`) | **`FedGuard-XAI` / `FedXAI-Consensus`** | Improvement |
|---|---|---|---|
| **Parameters** | `202,114` | **`40,756`** (`Exact20: 39,230`) | **79.8% smaller** |
| **Comm Bandwidth (`α=0.1, 100 CRs`)** | `1,542.0 MB` | **`310.9 MB`** (`Exact20: 299.3 MB`) | **79.8% less bandwidth** |
| **Runtime (`α=0.1, 100 CRs`)** | `79.2 s` (`TabTF-Prox: 86.4 s`) | **`37.4 s`** | **52.8% faster (`2.1×`)** |
| **XAI Deletion AUC (↓ better)** | `RF Gini: 0.7618` / `Random: 0.7894` | **`GFA: 0.7408` / `Consensus: 0.7524`** | **More faithful** (zero raw data!) |
| **XAI Comprehensiveness@5 (↑ better)** | `RF Gini: 0.1418` / `Random: -0.0025` | **`Consensus: 0.2217` / `GFA: 0.1920`** | **`+56.4%` rel** |
| **XAI Cross-`α` Stability** | Not measured | **Spearman `ρ = 0.752`, Top-5 Jaccard = `0.603`** | Consistent across skews |

![FedXAI-Consensus Global Features and Faithfulness Curves](outputs/figures/fig7_fedxai_global_faithfulness.png)

---

## 🎯 Exact Confusion Matrices (Visual Proof of Fraud Detection Gain)

![Kaggle Ethereum Confusion Matrices](outputs/figures/cm_fig1_kaggle_iid_noniid.png)

| Scenario (Test Set, `seed = 42`) | Baseline (`TN / FP / FN / TP`) | **`FedGuard-XAI`** (`TN / FP / FN / TP`) | Exact Error Reduction |
|---|---|---|---|
| **Kaggle IID** (`436` Frauds) | `2NN-SGD`: `1533 / 0 / 436 / 0` *(0% caught, W-F1=0.682!)*<br>`TabTF-Adam`: `1496 / 37 / 84 / 352` | **`1513 / 20 / 18 / 418`** *(95.9% recall)* | **`95.9%` fewer FN** vs 2NN-SGD; **`78.6%` fewer FN & `45.9%` fewer FP** vs TabTF |
| **Kaggle `α=0.1`** (`436` Frauds) | `2NN-SGD`: `1532 / 1 / 433 / 3` *(0.7% caught!)*<br>`TabTF-Adam`: `1529 / 4 / 126 / 310` | **`1476 / 57 / 15 / 421`** *(96.6% recall)* | **`96.5%` fewer FN** vs 2NN-SGD; **`88.1%` fewer FN** vs TabTF |
| **30% Sign-Flip** (`α=0.1`) | `2NN-FedAvg`: `0 / 1533 / 0 / 436` *(MCC=0.000)* | **`1475 / 58 / 43 / 393`** *(MCC=0.853)* | **`96.2%` fewer false alarms (`FP`)** vs FedAvg |
| **30% Label-Flip** (`α=0.1`) | `CoordMedian`: `1157 / 376 / 13 / 423` | **`1443 / 90 / 19 / 417`** *(MCC=0.852)* | **`76.1%` fewer false alarms (`FP`)** vs CoordMedian |
| **FuseChain `α=0.1`** (`1,148` Scams) | `2NN-SGD`: `5900 / 7 / 893 / 255`<br>`TabTF-Prox`: `5907 / 0 / 1071 / 77` | **`4833 / 1074 / 129 / 1019`** *(88.8% recall)* | **`85.6%–88.0%` fewer missed scams (`FN`)** |
| **FuseChain `α=0.01`** (`1,148` Scams) | `TabTF-Prox`: `5907 / 0 / 1148 / 0` *(0% caught!)* | **`5718 / 189 / 712 / 436`** *(38.0% recall)* | **`436` scams recovered from complete collapse** |

![Byzantine Attack Confusion Matrices](outputs/figures/cm_fig2_byzantine_attacks.png)

---

## 🧩 How Each Improvement Happened (Ablation & Leakage Proof)

### Exp 2: Forensic Leakage Audit (`α = 0.1, C = 0.5`)
| Configuration | Leaky (Pre-Split Global Impute) | Strict (Train-Fold Only) | Leakage Inflation |
|---|---|---|---|
| `2NN-FedAvg-SGD` | Acc=`0.8959`, F1=`0.7007`, PR=`0.9022` | Acc=`0.7798`, **F1=`0.0136`**, PR=`0.7136` | **`-68.7 pp` F1** |
| `2NN-FedAvg-Adam` | Acc=`0.9052`, F1=`0.6201`, PR=`0.9471` | Acc=`0.8725`, F1=`0.5580`, PR=`0.7850` | **`-6.2 pp` F1** |
| `TabTF-FedAvg-Adam` | Acc=`0.8845`, F1=`0.5752`, PR=`0.8936` | Acc=`0.7379`, F1=`0.3265`, PR=`0.6391` | **`-24.9 pp` F1** |

### Exp 3: 5-Seed Incremental Ablation (`C = 0.5`)
| Variant | `α=0.1` F1 / PR | `α=0.01` F1 / PR | Why It Changed Performance |
|---|---|---|---|
| `V0_2NN_FedAvg_Hasan` | `0.115 / 0.723` | `0.220 / 0.713` | Raw `StandardScaler` + unclipped outliers collapse |
| `V1_2NN_FedAvg_CleanPrep` | **`0.792 / 0.920`** | **`0.831 / 0.939`** | `signed-log1p` + `RobustScaler` alone adds **`+67.7 pp` F1**! |
| `V2_FTGRN_FedAvg_CleanPrep` | **`0.905 / 0.991`** | **`0.848 / 0.981`** | `FT-GRN` + `GFA` captures token interactions smoothly |
| `V3_FTGRN_FedLAProx_NoCV` | `0.833 / 0.952` | **`0.736 / 0.878`** | Adds LA-Focal + Absent-Class Guard + Prox + Grad Clip |
| `V4_FTGRN_FedLAProx` | `0.853 / 0.943` | `0.344 / 0.651` | Control variates help `α=0.1`, destabilize `18/20` single-class `α=0.01` |
| `V5_FedGuard_XAI_20Flags` | **`0.875 / 0.954`** | `0.415 / 0.759` | Adds `TrustTrim` (`~3%` benign cost, **`+72.5 pp`** attack survival!) |
| `V6_FedGuard_XAI_Full42` | **`0.900 / 0.974`** | **`0.565 / 0.858`** | Full 42 non-zero features + full Byzantine defense |

![Ablation and Efficiency Pareto Frontier](outputs/figures/fig4_ablation_and_efficiency.png)

---

## ⚖️ Honest Trade-offs & Limitations

To maintain IEEE-grade scientific rigor, we explicitly report all observed trade-offs:
1. **Compute vs. `2NN`:** `FT-GRN` (`40.8K` params, `37.4s`) is heavier than `2NN` (`1.5K` params, `3.2s`) — though `2NN-SGD` collapses to `0%` fraud recall, and `FT-GRN` is **79.8% smaller and 2.1× faster than `TabTF`**.
2. **Benign `TrustTrim` Security Tax:** ~`2.95 pp` lower F1 vs. undefended `FT-GRN-FedAvg` (`V2`) in clean `α=0.1` rounds, in exchange for **`+72.5 pp` survival under 30% poisoning**.
3. **Balanced IID Threshold on FuseChain:** Logit Adjustment boosts minority recall under Non-IID skew, slightly lowering IID F1 (`0.754` vs. `2NN-Adam 0.818`) while keeping identical PR-AUC (`0.8883` vs. `0.8888`).
4. **Control Variates at Extreme `α=0.01`:** On `18/20` single-class partitions, disabling control variates (`V3_NoCV = 0.736`) beat enabling them (`V4_+CV = 0.344`).
5. **High-Dimensional DP Noise (`ε ≤ 2`):** With only `K = 20` clients and `40.8K` parameters, `σ > 15` degrades utility sharply — cross-device deployments with `K ≥ 500` clients naturally suppress noise via `1/M` scaling.
6. **XAI Insertion AUC:** Centralized `RF Gini` (`0.894`, breaks FL privacy) slightly edges `FedXAI-Consensus` (`0.881`), while `Intrinsic-GFA` wins on **Deletion AUC (`0.741`)** and **Sufficiency@5 (`0.015` vs `0.040`)**.

---

## 📁 Repository Structure & Deliverables

```text
FedGuard-XAI-IEEE/
├── data/
│   ├── download_datasets.py        # Downloads Kaggle Ethereum & FuseChain parquet
│   ├── preprocessing.py            # Leakage-free signed-log1p + RobustScaler + forensic stats
│   ├── partitioning.py             # IID & Dirichlet Non-IID partitioning
│   ├── transaction_dataset.csv     # Kaggle Ethereum (9,841 accounts)
│   └── fusechain_address_level.parquet  # FuseChain (35,272 addresses)
├── models/
│   ├── baselines.py                # Exact Hasan et al. Simple2NN & TabTF
│   └── ft_grn.py                   # Proposed FT-GRN with Intrinsic Gated Feature Attention
├── federated/
│   ├── losses.py                   # Smoothed Logit-Adjusted Focal Loss + Absent-Class Guard
│   └── algorithms.py               # FedAvg, FedProx, FedLA-Prox, TrustTrim, RDP-DP & Attacks
├── xai/
│   └── fed_xai.py                  # FedXAI-Consensus, RF Gini, Del/Ins AUC, Shapley, LIME
├── experiments/
│   ├── run_all_experiments.py      # Parallel 7-suite benchmark runner (5 seeds)
│   ├── recalibrate_exp5_dp.py      # Empirical DP clip norm calibration (clip = 0.07)
│   └── compute_confusion_matrices.py  # Exact TN/FP/FN/TP matrices across 6 scenarios
├── visualization/
│   ├── generate_figures.py         # Generates 8 IEEE 300-DPI figures
│   └── generate_cm_figures.py      # Generates 3 high-contrast Confusion Matrix heatmaps
├── notebooks/
│   └── FedGuard_XAI_Complete_Reproducible_Notebook.ipynb  # Pre-executed live ML notebook (7/7 cells)
├── outputs/
│   ├── all_results.json            # Master structured metrics for all 7 suites
│   ├── confusion_matrices.json     # Exact TN/FP/FN/TP counts
│   ├── table_exp*.csv              # Summary CSV tables
│   └── figures/                    # All 11 publication-grade PNG figures
├── docs/
│   ├── 01_Hasan2026_LineByLine_Highlighted_Supervisor_Guide.docx
│   ├── 02_FedGuard_XAI_IEEE_Research_Paper_Manuscript.docx
│   ├── 03_FedGuard_XAI_Improvement_ConfusionMatrix_Supervisor_Report.docx
│   ├── 04_ThreeWay_Comparison_BasePaper_vs_Nahiyan_vs_FedGuardXAI.docx
│   └── FedGuard_XAI_IEEE_LaTeX.tex # Overleaf-ready IEEEtran LaTeX source
├── build_notebook.py
├── build_supervisor_guide.py
├── build_ieee_manuscript.py
├── build_improvement_report.py
├── requirements.txt
├── setup_kernel.sh                 # Registers Jupyter kernel 'fedguard-ml'
└── launch_jupyter.command          # 1-click macOS JupyterLab launcher
```

---

## 🛠️ How to Setup & Run Everything Step-by-Step

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/SB-Sagor/FedGuard-XAI-IEEE.git
cd FedGuard-XAI-IEEE

# Create a fresh Python environment (recommended)
conda create -n fedguard python=3.11 -y
conda activate fedguard
pip install -r requirements.txt
```

### 2. Datasets (Already Included — Optional Re-Download)
Both datasets are included in `data/`. To re-download cleanly from source:
```bash
python data/download_datasets.py
```

### 3. Register Jupyter Kernel & Run the Interactive Notebook
```bash
# Register kernel (or run ./setup_kernel.sh on macOS with da.env)
python -m ipykernel install --user --name fedguard-ml --display-name "Python (FedGuard ML)"

# Option A: Execute headlessly from terminal (~27 seconds)
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=fedguard-ml \
  notebooks/FedGuard_XAI_Complete_Reproducible_Notebook.ipynb

# Option B: Open interactive JupyterLab in browser
jupyter lab notebooks/FedGuard_XAI_Complete_Reproducible_Notebook.ipynb
```

### 4. Reproduce All 7 Full Experiment Suites, Confusion Matrices & Figures
```bash
# Step 1: Run all 7 parallel multi-seed experiment suites
python -u experiments/run_all_experiments.py

# Step 2: Recalibrate Exp 5 DP clipping bound using empirical median update norm
python -u experiments/recalibrate_exp5_dp.py

# Step 3: Compute exact test-set confusion matrices (TN, FP, FN, TP)
python -u experiments/compute_confusion_matrices.py

# Step 4: Generate all 11 300-DPI IEEE & Confusion Matrix figures
python visualization/generate_figures.py
python visualization/generate_cm_figures.py
```

### 5. Regenerate Word (`.docx`) & IEEE LaTeX (`.tex`) Documents
All documents pull numbers dynamically from `outputs/all_results.json` and `outputs/confusion_matrices.json` (zero hardcoded results):
```bash
python build_supervisor_guide.py      # -> docs/01_Hasan2026_LineByLine_Highlighted_Supervisor_Guide.docx
python build_ieee_manuscript.py       # -> docs/02_...docx + docs/FedGuard_XAI_IEEE_LaTeX.tex
python build_improvement_report.py    # -> docs/03_FedGuard_XAI_Improvement_ConfusionMatrix_Supervisor_Report.docx
```

---

## 📖 Citation

If you use this codebase, forensic audit, or `FedGuard-XAI` framework in your research, please cite:

```bibtex
@article{fedguard_xai_2026,
  title={FedGuard-XAI: Drift-Resilient, Byzantine-Robust, and Faithfully Explainable Federated Learning for Fraud Detection in Non-IID Blockchain Transactions},
  author={Sheikh Sagor and Collaborators},
  year={2026},
  note={Extension and forensic audit of Hasan et al. (2026), DOI: 10.1016/j.bcra.2026.100511}
}

@article{hasan2026interpretable,
  title={Interpretable federated learning for fraud detection in non-IID blockchain transactions},
  author={Hasan, Mahmudul and Tomal, Md Raihanul Islam and Uddin, Md Palash},
  journal={Blockchain: Research and Applications},
  year={2026},
  doi={10.1016/j.bcra.2026.100511}
}
```

## 📄 License
This project is released for academic and research use under the MIT License.

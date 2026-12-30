"""Leakage-free & baseline preprocessing pipelines for Ethereum Fraud & FuseChain."""
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, StandardScaler

DATA_DIR = Path(__file__).resolve().parent

# Exact 20 features shown in Hasan et al. (2026) Fig. 5 (Global Explainability)
HASAN_20_FEATURES: List[str] = [
    "ERC20 uniq rec token name",
    "ERC20 max val sent",
    "ERC20 avg val rec",
    "ERC20 min val sent",
    "Avg min between received tnx",
    "ERC20 most sent token type",
    "total ether balance",
    "ERC20 total Ether received",
    "avg value sent to contract",
    "Number of Created Contracts",
    "Sent tnx",
    "ERC20 total Ether sent contract",
    "Avg min between sent tnx",
    "min value received",
    "Time Diff between first and last (Mins)",
    "total Ether sent",
    "Unique Received From Addresses",
    "Unique Sent To Addresses",
    "max val sent",
    "min val sent",
]


def _signed_log1p(arr: np.ndarray) -> np.ndarray:
    """Signed log1p handles heavy-tailed Ether values spanning 1e-9 to 1e9 and negatives."""
    return np.sign(arr) * np.log1p(np.abs(arr))


def _load_raw_ethereum() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "transaction_dataset.csv")
    df.columns = [c.strip() for c in df.columns]
    # Drop index/unnamed columns safely
    for drop_col in ["Unnamed: 0", "Index"]:
        if drop_col in df.columns:
            df = df.drop(columns=[drop_col])
    return df


def dataset_forensic_stats() -> Dict:
    """Compute exact forensic missingness & heavy-tail stats for the paper."""
    df = _load_raw_ethereum()
    erc20_missing_mask = df["ERC20 uniq rec token name"].isna()
    tok_missing_mask = df["ERC20 most sent token type"].isna()
    all_zero_cols = [
        c for c in df.columns
        if c not in ("Address", "FLAG")
        and pd.api.types.is_numeric_dtype(df[c])
        and (df[c].fillna(0) == 0).all()
    ]
    return {
        "ethereum_rows": int(len(df)),
        "ethereum_cols": int(df.shape[1]),
        "fraud_count": int(df["FLAG"].sum()),
        "normal_count": int((df["FLAG"] == 0).sum()),
        "fraud_rate": float(df["FLAG"].mean()),
        "erc20_missing_rows": int(erc20_missing_mask.sum()),
        "erc20_missing_fraud_rate": float(df.loc[erc20_missing_mask, "FLAG"].mean()),
        "erc20_present_fraud_rate": float(df.loc[~erc20_missing_mask, "FLAG"].mean()),
        "token_type_missing_rows": int(tok_missing_mask.sum()),
        "token_type_missing_fraud_rate": float(df.loc[tok_missing_mask, "FLAG"].mean()),
        "all_zero_cols": all_zero_cols,
        "total_ether_balance_min": float(df["total ether balance"].min()),
        "total_ether_balance_max": float(df["total ether balance"].max()),
        "erc20_max_val_sent_max": float(df["ERC20 max val sent"].max()),
    }


def _clean_cat_series(s: pd.Series) -> pd.Series:
    return s.astype("object").where(s.notna(), "__MISSING__").astype(str).str.strip()


def load_ethereum_data(
    mode: str = "fedguard_20",
    test_size: float = 0.2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Load Kaggle Ethereum Fraud Detection dataset under controlled preprocessing modes.

    Modes:
      - "hasan_baseline": Strict split, Hasan 20 features, mean/mode impute, ordinal/factorize, StandardScaler.
      - "hasan_leaky": Global pre-split mean/mode impute, factorize, StandardScaler (reproduces leakage flaw!).
      - "fedguard_20": Strict train-fold median impute + explicit ERC20 missingness flag +
                       train-fold freq encoding + signed-log1p + RobustScaler + clip[-10, 10] (exact 20 base features + 2 flags).
      - "fedguard_20_exact": Strict train-fold prep on the exact 20 features without extra flags (strict apples-to-apples).
      - "fedguard_full": Strict train-fold prep on all non-zero clean features + missingness flags.
    """
    df = _load_raw_ethereum()
    y = df["FLAG"].values.astype(np.int64)

    if mode == "hasan_leaky":
        # Deliberately leak global stats before splitting to measure leakage delta
        work = df[HASAN_20_FEATURES].copy()
        feat_names = list(work.columns)
        for c in feat_names:
            if pd.api.types.is_numeric_dtype(work[c]):
                work[c] = work[c].fillna(work[c].mean())
            else:
                mode_val = work[c].mode(dropna=True)
                fill_v = mode_val.iloc[0] if len(mode_val) > 0 else "UNKNOWN"
                work[c] = work[c].fillna(fill_v).astype(str)
                work[c] = pd.factorize(work[c])[0].astype(np.float64)
        X_all = StandardScaler().fit_transform(work.values.astype(np.float64))
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_all, y, test_size=test_size, stratify=y, random_state=seed
        )
        return (
            np.clip(X_tr, -15, 15).astype(np.float32),
            y_tr,
            np.clip(X_te, -15, 15).astype(np.float32),
            y_te,
            feat_names,
        )

    # Strict leakage-free train/test split FIRST
    idx_all = np.arange(len(df))
    idx_tr, idx_te = train_test_split(
        idx_all, test_size=test_size, stratify=y, random_state=seed
    )
    df_tr = df.iloc[idx_tr].copy()
    df_te = df.iloc[idx_te].copy()
    y_tr, y_te = y[idx_tr], y[idx_te]

    if mode == "hasan_baseline":
        feat_names = list(HASAN_20_FEATURES)
        X_tr_list, X_te_list = [], []
        for c in feat_names:
            if pd.api.types.is_numeric_dtype(df_tr[c]):
                m = float(df_tr[c].mean())
                X_tr_list.append(df_tr[c].fillna(m).values.astype(np.float64))
                X_te_list.append(df_te[c].fillna(m).values.astype(np.float64))
            else:
                mode_val = df_tr[c].mode(dropna=True)
                fill_v = str(mode_val.iloc[0]) if len(mode_val) > 0 else "UNKNOWN"
                tr_s = df_tr[c].fillna(fill_v).astype(str)
                te_s = df_te[c].fillna(fill_v).astype(str)
                vocab = {k: float(i) for i, k in enumerate(sorted(tr_s.unique()))}
                X_tr_list.append(tr_s.map(vocab).fillna(-1.0).values)
                X_te_list.append(te_s.map(vocab).fillna(-1.0).values)
        X_tr_raw = np.column_stack(X_tr_list)
        X_te_raw = np.column_stack(X_te_list)
        scaler = StandardScaler().fit(X_tr_raw)
        X_tr = np.clip(scaler.transform(X_tr_raw), -15, 15).astype(np.float32)
        X_te = np.clip(scaler.transform(X_te_raw), -15, 15).astype(np.float32)
        return X_tr, y_tr, X_te, y_te, feat_names

    if mode in ("fedguard_20", "fedguard_20_exact"):
        base_cols = list(HASAN_20_FEATURES)
        add_flags = mode == "fedguard_20"
    elif mode == "fedguard_full":
        drop_cols = {"Address", "FLAG"}
        base_cols = []
        for c in df_tr.columns:
            if c in drop_cols:
                continue
            if pd.api.types.is_numeric_dtype(df_tr[c]):
                if (df_tr[c].fillna(0) == 0).all():
                    continue
                if df_tr[c].nunique(dropna=True) <= 1:
                    continue
            base_cols.append(c)
        add_flags = True
    else:
        raise ValueError(f"Unknown preprocessing mode: {mode}")

    X_tr_cols, X_te_cols, feat_names = [], [], []

    # Optional explicit domain missingness indicators (computed purely per row, zero leakage!)
    if add_flags:
        X_tr_cols.append(df_tr["ERC20 uniq rec token name"].isna().astype(np.float64).values)
        X_te_cols.append(df_te["ERC20 uniq rec token name"].isna().astype(np.float64).values)
        feat_names.append("erc20_missing_flag")
        X_tr_cols.append(df_tr["ERC20 most sent token type"].isna().astype(np.float64).values)
        X_te_cols.append(df_te["ERC20 most sent token type"].isna().astype(np.float64).values)
        feat_names.append("token_type_missing_flag")

    numeric_indices = []
    for c in base_cols:
        if pd.api.types.is_numeric_dtype(df_tr[c]):
            tr_v = df_tr[c].replace([np.inf, -np.inf], np.nan)
            te_v = df_te[c].replace([np.inf, -np.inf], np.nan)
            med = float(tr_v.median()) if tr_v.notna().any() else 0.0
            tr_arr = _signed_log1p(tr_v.fillna(med).values.astype(np.float64))
            te_arr = _signed_log1p(te_v.fillna(med).values.astype(np.float64))
            numeric_indices.append(len(feat_names))
            X_tr_cols.append(tr_arr)
            X_te_cols.append(te_arr)
            feat_names.append(c)
        else:
            # Train-fold frequency encoding (robust to unseen token names at test time!)
            tr_s = _clean_cat_series(df_tr[c])
            te_s = _clean_cat_series(df_te[c])
            freqs = tr_s.value_counts(normalize=True).to_dict()
            tr_arr = np.log1p(tr_s.map(freqs).fillna(0.0).values * 100.0)
            te_arr = np.log1p(te_s.map(freqs).fillna(0.0).values * 100.0)
            numeric_indices.append(len(feat_names))
            X_tr_cols.append(tr_arr)
            X_te_cols.append(te_arr)
            feat_names.append(c)

    X_tr = np.column_stack(X_tr_cols)
    X_te = np.column_stack(X_te_cols)

    # Fit RobustScaler ONLY on training fold numeric columns; fallback to std if IQR == 0
    for j in numeric_indices:
        q25, q50, q75 = np.percentile(X_tr[:, j], [25, 50, 75])
        iqr = q75 - q25
        scale = iqr if iqr > 1e-6 else (float(np.std(X_tr[:, j])) if np.std(X_tr[:, j]) > 1e-6 else 1.0)
        X_tr[:, j] = (X_tr[:, j] - q50) / scale
        X_te[:, j] = (X_te[:, j] - q50) / scale

    X_tr = np.clip(X_tr, -10.0, 10.0).astype(np.float32)
    X_te = np.clip(X_te, -10.0, 10.0).astype(np.float32)
    return X_tr, y_tr, X_te, y_te, feat_names


def load_fusechain_data(
    test_size: float = 0.2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Load FuseChain (35,272 Ethereum addresses) with strict leakage-free preprocessing."""
    df = pd.read_parquet(DATA_DIR / "fusechain_address_level.parquet")
    df.columns = [c.strip() for c in df.columns]
    y = df["is_scam"].values.astype(np.int64)
    feat_names = [
        c for c in df.columns
        if c not in ("address", "is_scam") and pd.api.types.is_numeric_dtype(df[c])
    ]

    idx_tr, idx_te = train_test_split(
        np.arange(len(df)), test_size=test_size, stratify=y, random_state=seed
    )
    X_tr_raw = df.iloc[idx_tr][feat_names].replace([np.inf, -np.inf], np.nan).values.astype(np.float64)
    X_te_raw = df.iloc[idx_te][feat_names].replace([np.inf, -np.inf], np.nan).values.astype(np.float64)

    # Train-fold median imputation + signed-log1p
    meds = np.nanmedian(X_tr_raw, axis=0)
    meds = np.where(np.isnan(meds), 0.0, meds)
    X_tr_raw = np.where(np.isnan(X_tr_raw), meds, X_tr_raw)
    X_te_raw = np.where(np.isnan(X_te_raw), meds, X_te_raw)

    X_tr_log = _signed_log1p(X_tr_raw)
    X_te_log = _signed_log1p(X_te_raw)

    # Train-fold RobustScaler with IQR fallback
    X_tr = np.empty_like(X_tr_log)
    X_te = np.empty_like(X_te_log)
    for j in range(X_tr_log.shape[1]):
        q25, q50, q75 = np.percentile(X_tr_log[:, j], [25, 50, 75])
        iqr = q75 - q25
        scale = iqr if iqr > 1e-6 else (float(np.std(X_tr_log[:, j])) if np.std(X_tr_log[:, j]) > 1e-6 else 1.0)
        X_tr[:, j] = (X_tr_log[:, j] - q50) / scale
        X_te[:, j] = (X_te_log[:, j] - q50) / scale

    X_tr = np.clip(X_tr, -10.0, 10.0).astype(np.float32)
    X_te = np.clip(X_te, -10.0, 10.0).astype(np.float32)
    return X_tr, y[idx_tr], X_te, y[idx_te], feat_names

#!/usr/bin/env python3
"""
04_ablations.py — Ablation Studies

1. Bank C Coverage Sweep (100% to 0%)
2. Leave-One-Bank-Out
3. Fusion Weight Sensitivity
"""

import sys, os
os.environ["OBJC_DISABLE_INITIALIZE_FORK_SAFETY"] = "YES"
os.environ["JOBLIB_MULTIPROCESSING"] = "0"
sys.path.insert(0, os.path.abspath(".."))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sklearn.model_selection import StratifiedKFold
from datetime import datetime

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
RESULTS_DIR = Path("../data/results")
FIGURES_DIR = RESULTS_DIR / "figures"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


df_a = pd.read_csv("../data/processed/tx_dataset_bankA.csv")
df_b = pd.read_csv("../data/processed/tx_dataset_bankB.csv")
df_c = pd.read_csv("../data/processed/tx_dataset_bankC.csv")
df_labels = pd.read_csv("../data/processed/tx_labels.csv")

y = df_labels["fraud_binary"].values
label_types = df_labels["label_type"].values

A_f = [c for c in df_a.columns if c != "address" and df_a[c].dtype in ["int64","float64"]]
B_f = [c for c in df_b.columns if c != "address" and df_b[c].dtype in ["int64","float64"]]
C_f = [c for c in df_c.columns if c != "address" and df_c[c].dtype in ["int64","float64"]]

X_a = df_a[A_f].replace([np.inf,-np.inf],0).fillna(0).values
X_b = df_b[B_f].replace([np.inf,-np.inf],0).fillna(0).values
X_c = df_c[C_f].replace([np.inf,-np.inf],0).fillna(0).values

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

def train_eval(X, y, skf):
    oof = np.full(len(y), np.nan)
    for tr, te in skf.split(X, y):
        rf = RandomForestClassifier(n_estimators=200, max_depth=12,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1)
        rf.fit(X[tr], y[tr])
        oof[te] = rf.predict_proba(X[te])[:,1]
    return oof

# --- Ablation 1: Coverage Sweep ---

print("ABLATION 1: BANK C COVERAGE SWEEP")


positive_idx = np.where(y == 1)[0]
coverages = [1.0, 0.7, 0.5, 0.3, 0.1, 0.0]
cov_results = []

# A and B don't change with coverage — train once
oof_a_cov = train_eval(X_a, y, skf)
oof_b_cov = train_eval(X_b, y, skf)
mask_h = np.array([lt == "holdout" for lt in label_types])

for cov in coverages:
    rng = np.random.RandomState(RANDOM_STATE)
    X_cm = X_c.copy()
    n_mask = int(len(positive_idx) * (1.0 - cov))
    if 0 < n_mask < len(positive_idx):
        X_cm[rng.choice(positive_idx, n_mask, replace=False)] = 0
    elif cov == 0:
        X_cm[:] = 0

    oof_c = train_eval(X_cm, y, skf)
    fusion = (oof_a_cov + oof_b_cov + oof_c) / 3.0
    v = ~np.isnan(fusion)
    
    hs = fusion[mask_h & v]
    hr = (hs >= 0.5).sum() / max(len(hs), 1) if len(hs) > 0 else 0
    
    vc = ~np.isnan(oof_c)
    c_auc = roc_auc_score(y[vc], oof_c[vc]) if vc.sum() > 0 and y[vc].sum() > 0 else 0
    f_auc = roc_auc_score(y[v], fusion[v]) if v.sum() > 0 and y[v].sum() > 0 else 0
    
    cov_results.append({"coverage": cov, "fusion_auc": f_auc, "c_only_auc": c_auc, "holdout_recall": hr})
    print(f"  {cov:.0%}: Fusion={f_auc:.4f} C-only={c_auc:.4f} Holdout={hr:.3f}")

df_cov = pd.DataFrame(cov_results)
df_cov.to_csv(RESULTS_DIR / "ablation_coverage.csv", index=False)

fig, ax1 = plt.subplots(figsize=(10, 6))
ax1.plot(df_cov["coverage"], df_cov["fusion_auc"], "o-", color="#9b59b6", lw=2, label="Fusion AUC")
ax1.plot(df_cov["coverage"], df_cov["c_only_auc"], "s--", color="#2ecc71", lw=2, label="C-only AUC")
ax1.set_xlabel("Bank C Coverage"); ax1.set_ylabel("ROC-AUC"); ax1.legend(loc="lower right")
ax1.set_title("Bank C Coverage Sweep")
ax2 = ax1.twinx()
ax2.plot(df_cov["coverage"], df_cov["holdout_recall"], "^-.", color="#e74c3c", lw=2)
ax2.set_ylabel("Holdout Recall", color="#e74c3c")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "ablation_coverage.png", dpi=150, bbox_inches="tight")
plt.close()

# --- Ablation 2: Leave-One-Out ---

print("ABLATION 2: LEAVE-ONE-BANK-OUT")


combos = {"A+B+C": [X_a,X_b,X_c], "B+C": [X_b,X_c], "A+C": [X_a,X_c],
          "A+B": [X_a,X_b], "A": [X_a], "B": [X_b], "C": [X_c]}
lobo = []
for name, Xs in combos.items():
    oof = train_eval(np.hstack(Xs), y, skf)
    v = ~np.isnan(oof)
    auc = roc_auc_score(y[v], oof[v]) if v.sum() > 0 and y[v].sum() > 0 else 0
    mask_h = np.array([lt == "holdout" for lt in label_types])
    hs = oof[mask_h & v]; hr = (hs >= 0.5).sum() / max(len(hs),1) if len(hs) > 0 else 0
    lobo.append({"combo": name, "auc": auc, "holdout_recall": hr})
    print(f"  {name:10s}: AUC={auc:.4f} Holdout={hr:.3f}")

df_lobo = pd.DataFrame(lobo).sort_values("auc", ascending=False)
df_lobo.to_csv(RESULTS_DIR / "ablation_lobo.csv", index=False)

fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(range(len(df_lobo)), df_lobo["auc"], color="#3498db", alpha=0.85)
ax.set_yticks(range(len(df_lobo))); ax.set_yticklabels(df_lobo["combo"])
ax.set_xlabel("ROC-AUC"); ax.set_title("Leave-One-Bank-Out")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "ablation_lobo.png", dpi=150, bbox_inches="tight")
plt.close()

# --- Ablation 3: Weight Sensitivity ---

print("ABLATION 3: WEIGHT SENSITIVITY")


oof_a = train_eval(X_a, y, skf)
oof_b = train_eval(X_b, y, skf)
oof_c = train_eval(X_c, y, skf)

wt_results = []
for wa in np.arange(0, 1.05, 0.1):
    for wb in np.arange(0, 1.05 - wa, 0.1):
        wc = round(1.0 - wa - wb, 1)
        if wc < 0: continue
        f = wa*oof_a + wb*oof_b + wc*oof_c
        v = ~np.isnan(f)
        if v.sum() > 0 and y[v].sum() > 0:
            auc = roc_auc_score(y[v], f[v])
            mask_h = np.array([lt == "holdout" for lt in label_types])
            hs = f[mask_h & v]; hr = (hs >= 0.5).sum() / max(len(hs),1) if len(hs) > 0 else 0
            wt_results.append({"w_a": round(wa,1), "w_b": round(wb,1), "w_c": wc, "auc": auc, "holdout_recall": hr})

df_wt = pd.DataFrame(wt_results).sort_values("auc", ascending=False)
df_wt.to_csv(RESULTS_DIR / "ablation_weights.csv", index=False)

print(f"Best AUC weights: {df_wt.iloc[0].to_dict()}")
print(f"AUC range: {df_wt['auc'].min():.4f} - {df_wt['auc'].max():.4f}")


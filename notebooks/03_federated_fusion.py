#!/usr/bin/env python3
"""
03_federated_fusion.py — Multi-Party Prediction Fusion Experiment

THE KEY EXPERIMENT:
  Can federated fusion of Banks A+B+C detect fraud addresses that
  Bank C (community intelligence) alone cannot see?

Bank roles:
  Bank A (Transactional)  — financial institution; sees tx volumes, counts,
                            ratios, and mempool activity.
  Bank B (Address)        — blockchain analytics firm; sees static address
                            profiling AND 1-hop graph neighborhood features.
  Bank C (Community)      — fraud intelligence consortium; sees OFAC sanctions,
                            Chainabuse community reports, darknet/ransomware tags.
                            Knows only 70% of fraud DB (holdout is invisible).

Architecture:
  Bank A (Transactional) -> RF -> P(fraud|A)
  Bank B (Address)       -> RF -> P(fraud|B)
  Bank C (Community-70%) -> RF -> P(fraud|C)  <- blind to holdout fraud
  Fusion                 -> weighted avg of P(A), P(B), P(C)
  Oracle                 -> RF on all features (upper bound)

Evaluation:
  1. Overall ROC-AUC / PR-AUC on all fraud
  2. Holdout detection rate: recall on the 30% fraud that C never saw
  3. Ablation: A+B only (no community intel) vs C only vs fusion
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
from sklearn.metrics import (
    roc_auc_score, average_precision_score, roc_curve,
    precision_recall_curve, f1_score,
)
from sklearn.model_selection import StratifiedKFold
from datetime import datetime

warnings.filterwarnings("ignore")
plt.style.use("seaborn-v0_8-whitegrid")

RANDOM_STATE = 42
RESULTS_DIR = Path("../data/results")
FIGURES_DIR = RESULTS_DIR / "figures"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


print("MULTI-PARTY FEDERATED PREDICTION FUSION")


# Step 1: Load Data

df_a = pd.read_csv("../data/processed/tx_dataset_bankA.csv")
df_b = pd.read_csv("../data/processed/tx_dataset_bankB.csv")
df_c = pd.read_csv("../data/processed/tx_dataset_bankC.csv")
df_labels = pd.read_csv("../data/processed/tx_labels.csv")

print(f"Bank A: {df_a.shape}  |  Bank B: {df_b.shape}  |  Bank C: {df_c.shape}")

y = df_labels["fraud_binary"].values
label_types = df_labels["label_type"].values

mask_holdout = np.array([lt == "holdout" for lt in label_types])
mask_known = np.array([lt == "known" for lt in label_types])
n_holdout = mask_holdout.sum()

print(f"\nLabels: {len(y):,} total")
print(f"  Fraud:   {(y==1).sum():,} ({100*(y==1).mean():.1f}%)")
print(f"    Known (C sees):     {mask_known.sum():,}")
print(f"    Holdout (C blind):  {n_holdout:,}")
print(f"  Clean:   {(y==0).sum():,} ({100*(y==0).mean():.1f}%)")

assert y.sum() >= 10, f"Need >=10 positives, got {y.sum()}"

# Step 2: Feature Matrices

A_feats = [c for c in df_a.columns if c != "address" and df_a[c].dtype in ["int64","float64"]]
B_feats = [c for c in df_b.columns if c != "address" and df_b[c].dtype in ["int64","float64"]]
C_feats = [c for c in df_c.columns if c != "address" and df_c[c].dtype in ["int64","float64"]]

X_a = df_a[A_feats].replace([np.inf, -np.inf], 0).fillna(0).values
X_b = df_b[B_feats].replace([np.inf, -np.inf], 0).fillna(0).values
X_c = df_c[C_feats].replace([np.inf, -np.inf], 0).fillna(0).values
X_oracle = np.hstack([X_a, X_b, X_c])
X_ab = np.hstack([X_a, X_b])

print(f"\nFeatures: A={X_a.shape[1]} B={X_b.shape[1]} C={X_c.shape[1]} Oracle={X_oracle.shape[1]}")

# Step 3: 5-Fold CV Training


print("TRAINING — 5-FOLD STRATIFIED CV")


skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

banks = {
    "Bank A (Transactional)": X_a,
    "Bank B (Address)": X_b,
    "Bank C (Community-70%)": X_c,
    "A+B (No Community Intel)": X_ab,
    "Oracle (All Pooled)": X_oracle,
}

all_results = {}
oof_preds = {}

for bank_name, X_bank in banks.items():
    print(f"\n--- {bank_name} ---")
    oof_prob = np.full(len(y), np.nan)
    fold_metrics = []
    
    for fold, (tr_idx, te_idx) in enumerate(skf.split(X_bank, y)):
        model = RandomForestClassifier(
            n_estimators=300, max_depth=15,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1,
        )
        model.fit(X_bank[tr_idx], y[tr_idx])
        y_prob = model.predict_proba(X_bank[te_idx])[:, 1]
        oof_prob[te_idx] = y_prob
        
        y_te = y[te_idx]
        if 0 < y_te.sum() < len(y_te):
            auc = roc_auc_score(y_te, y_prob)
            pr = average_precision_score(y_te, y_prob)
            f1 = f1_score(y_te, (y_prob >= 0.5).astype(int))
            fold_metrics.append({"auc": auc, "pr_auc": pr, "f1": f1})
            print(f"  Fold {fold+1}: AUC={auc:.4f} PR-AUC={pr:.4f} F1={f1:.4f}")
    
    oof_preds[bank_name] = oof_prob
    if fold_metrics:
        m = {k: np.mean([f[k] for f in fold_metrics]) for k in ["auc","pr_auc","f1"]}
        m["auc_std"] = np.std([f["auc"] for f in fold_metrics])
        all_results[bank_name] = m
        print(f"  Mean: AUC={m['auc']:.4f}+/-{m['auc_std']:.4f}")


# Step 4: Prediction Fusion

print("PREDICTION FUSION")


p_a = oof_preds["Bank A (Transactional)"]
p_b = oof_preds["Bank B (Address)"]
p_c = oof_preds["Bank C (Community-70%)"]

fusions = {
    "Fusion (Equal)":            (p_a + p_b + p_c) / 3.0,
    "Fusion (Community-heavy)":  0.25*p_a + 0.25*p_b + 0.50*p_c,
    "Fusion (Transactional-heavy)": 0.35*p_a + 0.35*p_b + 0.30*p_c,
}

for fname, fprob in fusions.items():
    valid = ~np.isnan(fprob)
    if valid.sum() > 0 and y[valid].sum() > 0:
        auc = roc_auc_score(y[valid], fprob[valid])
        pr = average_precision_score(y[valid], fprob[valid])
        f1 = f1_score(y[valid], (fprob[valid] >= 0.5).astype(int))
        all_results[fname] = {"auc": auc, "auc_std": 0, "pr_auc": pr, "f1": f1}
        oof_preds[fname] = fprob
        print(f"  {fname}: AUC={auc:.4f} PR-AUC={pr:.4f} F1={f1:.4f}")


# Step 5: HOLDOUT DETECTION (the key experiment)


print("HOLDOUT FRAUD DETECTION (THE KEY RESULT)")


if n_holdout > 0:
    print(f"Holdout fraud transactions: {n_holdout}\n")
    
    holdout_rows = []
    for name, probs in oof_preds.items():
        valid = ~np.isnan(probs)
        scores = probs[mask_holdout & valid]
        if len(scores) == 0:
            continue
        for thresh in [0.3, 0.5, 0.7]:
            det = (scores >= thresh).sum()
            holdout_rows.append({
                "method": name, "threshold": thresh,
                "detected": det, "total": len(scores),
                "recall": det / len(scores),
            })
    
    df_hold = pd.DataFrame(holdout_rows)
    
    print(f"Holdout recall at threshold=0.5:")
    print("-" * 70)
    t05 = df_hold[df_hold["threshold"] == 0.5].sort_values("recall", ascending=False)
    for _, r in t05.iterrows():
        bar = "#" * int(r["recall"] * 30) + "." * (30 - int(r["recall"] * 30))
        print(f"  {r['method']:30s} {r['detected']:4.0f}/{r['total']:.0f} = {r['recall']:.3f} [{bar}]")
    
    # The money finding
    c_recall  = t05[t05["method"] == "Bank C (Community-70%)"]["recall"].values
    ab_recall = t05[t05["method"] == "A+B (No Community Intel)"]["recall"].values

    if len(c_recall) > 0 and len(ab_recall) > 0:
        print(f"\n  KEY: Bank C (Community) alone catches {c_recall[0]:.1%} of holdout fraud")
        print(f"  KEY: A+B (Transactional+Address) catches {ab_recall[0]:.1%} of holdout fraud")
        print(f"  --> A+B adds {(ab_recall[0] - c_recall[0]):.1%} incremental detection")
    
    df_hold.to_csv(RESULTS_DIR / "holdout_detection_results.csv", index=False)


# Step 6: Results Table

print("FULL RESULTS")


rows = [{"Method": n, "ROC-AUC": m["auc"], "AUC_std": m.get("auc_std",0),
         "PR-AUC": m["pr_auc"], "F1": m["f1"]} for n, m in all_results.items()]
df_summary = pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False)
print(df_summary.to_string(index=False, float_format="%.4f"))
df_summary.to_csv(RESULTS_DIR / "fusion_results.csv", index=False)


# Step 7: Figures

print("\nGenerating figures...")

colors = {
    "Bank A (Transactional)":        "#3498db",
    "Bank B (Address)":              "#e67e22",
    "Bank C (Community-70%)":        "#2ecc71",
    "A+B (No Community Intel)":      "#f39c12",
    "Fusion (Equal)":                "#9b59b6",
    "Fusion (Community-heavy)":      "#8e44ad",
    "Fusion (Transactional-heavy)":  "#6c3483",
    "Oracle (All Pooled)":           "#c0392b",
}

# Figure 1: ROC + PR + Bar
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
fig.suptitle("Bitcoin Fraud Detection - Federated Fusion", fontsize=14, fontweight="bold")

ax = axes[0]
methods = df_summary["Method"].tolist()
aucs = df_summary["ROC-AUC"].tolist()
ax.barh(range(len(methods)), aucs,
        color=[colors.get(m, "#95a5a6") for m in methods], alpha=0.85)
ax.set_yticks(range(len(methods)))
ax.set_yticklabels(methods, fontsize=7)
ax.set_xlabel("ROC-AUC"); ax.set_title("Performance"); ax.set_xlim(0, 1.05)

ax = axes[1]
for name, probs in oof_preds.items():
    v = ~np.isnan(probs)
    if v.sum() > 0 and y[v].sum() > 0:
        fpr, tpr, _ = roc_curve(y[v], probs[v])
        ax.plot(fpr, tpr, label=f"{name} ({roc_auc_score(y[v], probs[v]):.3f})",
                color=colors.get(name, "#95a5a6"), lw=2)
ax.plot([0,1],[0,1],"k--",alpha=0.3)
ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title("ROC Curves")
ax.legend(fontsize=5, loc="lower right")

ax = axes[2]
for name, probs in oof_preds.items():
    v = ~np.isnan(probs)
    if v.sum() > 0 and y[v].sum() > 0:
        prec, rec, _ = precision_recall_curve(y[v], probs[v])
        ax.plot(rec, prec, label=f"{name} ({average_precision_score(y[v], probs[v]):.3f})",
                color=colors.get(name, "#95a5a6"), lw=2)
ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("PR Curves")
ax.legend(fontsize=5, loc="upper right")

plt.tight_layout()
plt.savefig(FIGURES_DIR / "fusion_main_results.png", dpi=150, bbox_inches="tight")
plt.close()

# Figure 2: Holdout detection
if n_holdout > 0:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Can Fusion Catch Unreported Fraud?", fontsize=13, fontweight="bold")
    
    ax = axes[0]
    t05s = df_hold[df_hold["threshold"]==0.5].sort_values("recall")
    ax.barh(range(len(t05s)), t05s["recall"],
            color=[colors.get(m,"#95a5a6") for m in t05s["method"]], alpha=0.85)
    ax.set_yticks(range(len(t05s)))
    ax.set_yticklabels(t05s["method"], fontsize=7)
    ax.set_xlabel("Holdout Recall @0.5"); ax.set_title("Detection of UNREPORTED Fraud")
    ax.set_xlim(0, 1.05)
    
    # Right panel: KDE score distributions on holdout fraud.
    # Bank C is excluded — it outputs exactly 0.0 for all holdout addresses
    # (by design), which creates a spike that crushes the y-axis.
    ax = axes[1]
    holdout_methods = [
        "Bank A (Transactional)",
        "Bank B (Address)",
        "A+B (No Community Intel)",
        "Fusion (Equal)",
        "Fusion (Transactional-heavy)",
        "Oracle (All Pooled)",
    ]
    from scipy.stats import gaussian_kde
    for name in holdout_methods:
        if name not in oof_preds:
            continue
        sc = oof_preds[name][mask_holdout & ~np.isnan(oof_preds[name])]
        if len(sc) < 5:
            continue
        try:
            kde = gaussian_kde(sc, bw_method=0.15)
            xs = np.linspace(0, 1, 200)
            ax.plot(xs, kde(xs), label=name, color=colors.get(name, "#95a5a6"), lw=2)
            ax.fill_between(xs, kde(xs), alpha=0.08, color=colors.get(name, "#95a5a6"))
        except Exception:
            ax.hist(sc, bins=30, alpha=0.3, label=name,
                    color=colors.get(name, "#95a5a6"), density=True)
    ax.axvline(0.5, color="red", ls="--", alpha=0.5, label="Threshold")
    ax.set_xlabel("Fraud Probability"); ax.set_ylabel("Density")
    ax.set_title("Score Distribution on Holdout Fraud\n(Bank C excluded — trivially 0 for all holdout)")
    ax.legend(fontsize=6, loc="upper left")
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "holdout_detection.png", dpi=150, bbox_inches="tight")
    plt.close()

# Figure 3: Feature importance
fig, axes = plt.subplots(1, 3, figsize=(18, 8))
fig.suptitle("Feature Importance by Bank", fontsize=13, fontweight="bold")

for idx, (name, X_bank, feats) in enumerate([
    ("Bank A", X_a, A_feats), ("Bank B", X_b, B_feats), ("Bank C", X_c, C_feats),
]):
    rf = RandomForestClassifier(n_estimators=200, max_depth=12,
                                 class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1)
    rf.fit(X_bank, y)
    imp = pd.Series(rf.feature_importances_, index=feats).nlargest(15).sort_values()
    ax = axes[idx]
    imp.plot(kind="barh", ax=ax, color=list(colors.values())[idx], alpha=0.85)
    ax.set_title(f"{name} Top 15"); ax.set_xlabel("Importance")

plt.tight_layout()
plt.savefig(FIGURES_DIR / "feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()


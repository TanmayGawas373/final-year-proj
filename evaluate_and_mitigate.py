# evaluate_and_mitigate.py
"""
Load saved model + data. Compute fairness metrics and apply mitigation algorithms:
 - baseline evaluation (loaded model)
 - reweighting (sample weights retrain)
 - SMOTE (oversample minority label retrain)
 - per-group thresholding (post-processing threshold adjust to equalize TPR)
 - global threshold optimization (post-processing threshold adjust to balance acc + fairness)

Outputs:
 - compas_fairness_summary.csv
 - compas_fairness_comparison.png
 - models: model_reweighted.pkl, model_smote.pkl, model_group_threshold.pkl, model_global_threshold.pkl
USAGE:
  python evaluate_and_mitigate.py
"""
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, roc_auc_score, confusion_matrix
)
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# ---------- Helpers: fairness metrics ----------
def demographic_parity_difference(y_true, y_pred, protected):
    groups = np.unique(protected)
    if len(groups) != 2:
        raise ValueError("Expected exactly two groups in protected.")
    g_priv, g_unpriv = sorted(groups)
    p_priv = np.mean(y_pred[protected == g_priv])
    p_unpriv = np.mean(y_pred[protected == g_unpriv])
    return p_unpriv - p_priv, p_priv, p_unpriv

def disparate_impact(y_true, y_pred, protected):
    diff, p_priv, p_unpriv = demographic_parity_difference(y_true, y_pred, protected)
    if p_priv == 0:
        return np.nan
    return p_unpriv / p_priv

def equalized_odds_difference(y_true, y_pred, protected):
    groups = np.unique(protected)
    if len(groups) != 2:
        raise ValueError("Expected exactly two groups in protected.")
    g_priv, g_unpriv = sorted(groups)

    def tpr_fpr(y_t, y_p, mask):
        if mask.sum() == 0:
            return 0.0, 0.0
        cm = confusion_matrix(y_t[mask], y_p[mask], labels=[0,1])
        tn, fp, fn, tp = cm.ravel()
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        return tpr, fpr

    tpr_priv, fpr_priv = tpr_fpr(y_true, y_pred, protected == g_priv)
    tpr_unpriv, fpr_unpriv = tpr_fpr(y_true, y_pred, protected == g_unpriv)
    return (tpr_unpriv - tpr_priv, fpr_unpriv - fpr_priv), (tpr_priv, tpr_unpriv), (fpr_priv, fpr_unpriv)

def print_metrics_small(y_true, y_score, y_pred, protected, title="Model"):
    print(f"--- {title} ---")
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"Recall: {recall_score(y_true, y_pred, zero_division=0):.4f}")
    try:
        print(f"AUC: {roc_auc_score(y_true, y_score):.4f}")
    except Exception:
        pass
    dp_diff, rp, ru = demographic_parity_difference(y_true, y_pred, protected)
    di = disparate_impact(y_true, y_pred, protected)
    (tpr_diff, fpr_diff), (tpr_p, tpr_u), (fpr_p, fpr_u) = equalized_odds_difference(y_true, y_pred, protected)
    print(f"Demographic parity difference (unpriv - priv): {dp_diff:.4f}")
    print(f"Positive rates: privileged {rp:.4f}, unprivileged {ru:.4f}")
    print(f"Disparate impact (unpriv/priv): {di if not np.isnan(di) else 'nan'}")
    print(f"Equalized odds diffs: TPR_diff {tpr_diff:.4f}, FPR_diff {fpr_diff:.4f}")
    print()

# ---------- Load saved artifacts ----------
if not Path("model_baseline.pkl").exists():
    raise FileNotFoundError("model_baseline.pkl not found — run train_and_save.py first.")
if not Path("scaler.pkl").exists():
    raise FileNotFoundError("scaler.pkl not found — run train_and_save.py first.")
if not Path("train_set.npz").exists() or not Path("test_set.npz").exists():
    raise FileNotFoundError("train_set.npz/test_set.npz not found — run train_and_save.py first.")

clf_baseline = joblib.load("model_baseline.pkl")
scaler = joblib.load("scaler.pkl")
train_np = np.load("train_set.npz", allow_pickle=True)
test_np = np.load("test_set.npz", allow_pickle=True)

X_train_raw, y_train, prot_train = train_np['X_train'], train_np['y_train'], train_np['prot_train']
X_test_raw, y_test, prot_test = test_np['X_test'], test_np['y_test'], test_np['prot_test']

X_train_scaled = scaler.transform(X_train_raw)
X_test_scaled = scaler.transform(X_test_raw)

# ---------- Baseline ----------
y_prob_baseline = clf_baseline.predict_proba(X_test_scaled)[:, 1]
y_pred_baseline = (y_prob_baseline >= 0.5).astype(int)
print_metrics_small(y_test, y_prob_baseline, y_pred_baseline, prot_test, title="Baseline (loaded model)")

# ---------- Reweighting ----------
p_y = y_train.mean()
weights = np.zeros(len(y_train), dtype=float)
for g in np.unique(prot_train):
    mask_g = (prot_train == g)
    p_y_g = y_train[mask_g].mean()
    p_y_g = max(p_y_g, 1e-6)
    weights[mask_g & (y_train == 1)] = p_y / p_y_g
    weights[mask_g & (y_train == 0)] = (1 - p_y) / max(1 - p_y_g, 1e-6)

clf_rw = LogisticRegression(solver='liblinear', random_state=0)
clf_rw.fit(X_train_scaled, y_train, sample_weight=weights)
y_prob_rw = clf_rw.predict_proba(X_test_scaled)[:, 1]
y_pred_rw = (y_prob_rw >= 0.5).astype(int)
print_metrics_small(y_test, y_prob_rw, y_pred_rw, prot_test, title="After Reweighting")
joblib.dump(clf_rw, "model_reweighted.pkl")

# ---------- SMOTE ----------
sm = SMOTE(random_state=0)
X_train_sm, y_train_sm = sm.fit_resample(X_train_scaled, y_train)
clf_sm = LogisticRegression(solver='liblinear', random_state=0)
clf_sm.fit(X_train_sm, y_train_sm)
y_prob_sm = clf_sm.predict_proba(X_test_scaled)[:, 1]
y_pred_sm = (y_prob_sm >= 0.5).astype(int)
print_metrics_small(y_test, y_prob_sm, y_pred_sm, prot_test, title="After SMOTE")
joblib.dump(clf_sm, "model_smote.pkl")

# ---------- Per-group Thresholding ----------
X_tr_sub, X_val, y_tr_sub, y_val, prot_tr_sub, prot_val = train_test_split(
    X_train_scaled, y_train, prot_train, test_size=0.30, random_state=1, stratify=y_train
)
clf_pg = LogisticRegression(solver='liblinear', random_state=0)
clf_pg.fit(X_tr_sub, y_tr_sub)
val_probs = clf_pg.predict_proba(X_val)[:, 1]

from sklearn.metrics import recall_score
overall_tpr = recall_score(y_val, (val_probs >= 0.5).astype(int), zero_division=0)

thresholds = {}
for g in np.unique(prot_val):
    probs_g = val_probs[prot_val == g]
    y_g = np.array(y_val)[prot_val == g]
    best_thr, best_diff = 0.5, 1.0
    for thr in np.linspace(0.0, 1.0, 101):
        tpr = recall_score(y_g, (probs_g >= thr).astype(int), zero_division=0)
        diff = abs(tpr - overall_tpr)
        if diff < best_diff:
            best_diff, best_thr = diff, thr
    thresholds[g] = best_thr

clf_full = LogisticRegression(solver='liblinear', random_state=0)
clf_full.fit(X_train_scaled, y_train)
test_probs_full = clf_full.predict_proba(X_test_scaled)[:, 1]

y_pred_group_thresh = np.zeros_like(y_test)
for g in np.unique(prot_test):
    mask = prot_test == g
    thr = thresholds.get(int(g), 0.5)
    y_pred_group_thresh[mask] = (test_probs_full[mask] >= thr).astype(int)

print_metrics_small(y_test, test_probs_full, y_pred_group_thresh, prot_test, title="After Per-Group Thresholding")
joblib.dump(clf_full, "model_group_threshold.pkl")

# ---------- Global Threshold Optimization ----------
print("\nRunning Global Threshold Optimization...")
X_tr_sub, X_val, y_tr_sub, y_val, prot_tr_sub, prot_val = train_test_split(
    X_train_scaled, y_train, prot_train, test_size=0.30, random_state=42, stratify=y_train
)
clf_gt = LogisticRegression(solver='liblinear', random_state=0)
clf_gt.fit(X_tr_sub, y_tr_sub)
val_probs = clf_gt.predict_proba(X_val)[:, 1]

best_thr, best_score = 0.5, -np.inf
for thr in np.linspace(0, 1, 101):
    y_val_pred = (val_probs >= thr).astype(int)
    acc = accuracy_score(y_val, y_val_pred)
    dp_diff, _, _ = demographic_parity_difference(y_val, y_val_pred, prot_val)
    score = acc - abs(dp_diff)
    if score > best_score:
        best_score, best_thr = score, thr

print(f"Selected Global Threshold: {best_thr:.3f}")
clf_gt_full = LogisticRegression(solver='liblinear', random_state=0)
clf_gt_full.fit(X_train_scaled, y_train)
test_probs_gt = clf_gt_full.predict_proba(X_test_scaled)[:, 1]
y_pred_gt = (test_probs_gt >= best_thr).astype(int)
print_metrics_small(y_test, test_probs_gt, y_pred_gt, prot_test, title="After Global Threshold Optimization")
joblib.dump(clf_gt_full, "model_global_threshold.pkl")

# ---------- Summary ----------
models = [
    ("Baseline", y_prob_baseline, y_pred_baseline),
    ("Reweighted", y_prob_rw, y_pred_rw),
    ("SMOTE", y_prob_sm, y_pred_sm),
    ("GroupThreshold", test_probs_full, y_pred_group_thresh),
    ("GlobalThreshold", test_probs_gt, y_pred_gt)
]

summary = []
for name, probs, pred in models:
    dp_diff, p_priv, p_unpriv = demographic_parity_difference(y_test, pred, prot_test)
    di = disparate_impact(y_test, pred, prot_test)
    (tpr_diff, fpr_diff), _, _ = equalized_odds_difference(y_test, pred, prot_test)
    summary.append({
        "method": name,
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "auc": roc_auc_score(y_test, probs),
        "dem_par_diff": dp_diff,
        "disp_impact": di,
        "tpr_diff": tpr_diff,
        "fpr_diff": fpr_diff
    })

summary_df = pd.DataFrame(summary).set_index("method")
summary_df = summary_df.round(4)
print("\nSummary:")
print(summary_df)

summary_df.to_csv("compas_fairness_summary.csv")
print("\nSaved compas_fairness_summary.csv")

# ---------- Visualization (original plot preserved) ----------
metrics_to_plot = {
    "accuracy": "Accuracy ↑",
    "dem_par_diff": "Demographic Parity Difference (→0 fairer)",
    "disp_impact": "Disparate Impact (→1 fairer)",
    "tpr_diff": "TPR Difference (→0 fairer)"
}

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()

for ax, (metric, title) in zip(axes, metrics_to_plot.items()):
    values = summary_df[metric]
    bars = ax.bar(values.index, values.values, color=["#ff7f0e", "#1f77b4", "#2ca02c", "#9467bd", "#8c564b"])
    ax.set_title(title)
    ax.set_xticklabels(values.index, rotation=20)
    ax.set_ylabel(metric)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{bar.get_height():.3f}",
                ha='center', va='bottom', fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.7)

plt.suptitle("Fairness & Performance Metrics — Before and After Mitigation", fontsize=14)
plt.tight_layout(rect=[0, 0.03, 1, 0.97])
plt.savefig("compas_fairness_comparison.png", dpi=300)
plt.show()

print("\nSaved fairness comparison plot as compas_fairness_comparison.png")

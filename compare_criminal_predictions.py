"""
compare_protected_predictions.py

Compares predicted criminal probabilities and outcomes
across protected groups for multiple fairness models:
 - Baseline
 - Reweighted
 - SMOTE
 - Group-Thresholded

Outputs:
 - compas_group_comparison.png (bar plot)
 - prints group-wise summary

Run:
  python compare_protected_predictions.py
"""

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from pathlib import Path

# ------------------ Load artifacts ------------------
required_files = [
    "model_baseline.pkl", "model_reweighted.pkl", "model_smote.pkl",
    "scaler.pkl", "test_set.npz"
]
for f in required_files:
    if not Path(f).exists():
        raise FileNotFoundError(f"Required file missing: {f}")

# Models and scaler
scaler = joblib.load("scaler.pkl")
models = {
    "Baseline": joblib.load("model_baseline.pkl"),
    "Reweighted": joblib.load("model_reweighted.pkl"),
    "SMOTE": joblib.load("model_smote.pkl"),
}

# Test data
test_np = np.load("test_set.npz", allow_pickle=True)
X_test = test_np["X_test"]
y_test = test_np["y_test"]
prot_test = test_np["prot_test"]  # protected attribute (e.g., race or sex)
X_test_scaled = scaler.transform(X_test)

# ------------------ Add group-thresholded model (if exists) ------------------
if Path("model_groupthreshold.pkl").exists():
    models["GroupThreshold"] = joblib.load("model_groupthreshold.pkl")

# ------------------ Compute per-group predictions ------------------
summary = []

groups = np.unique(prot_test)
group_names = {0: "Privileged", 1: "Unprivileged"}  # adjust as needed

for model_name, clf in models.items():
    probs = clf.predict_proba(X_test_scaled)[:, 1]
    preds = (probs >= 0.5).astype(int)

    for g in groups:
        mask = prot_test == g
        mean_prob = probs[mask].mean()
        positive_rate = preds[mask].mean()
        acc = (preds[mask] == y_test[mask]).mean()

        summary.append({
            "Model": model_name,
            "Group": group_names.get(int(g), str(g)),
            "Mean_Prob": mean_prob,
            "Positive_Rate": positive_rate,
            "Accuracy": acc
        })

df_summary = pd.DataFrame(summary)
print("\n=== Group-wise Predictions Summary ===")
print(df_summary.round(3))

# ------------------ Plot comparison ------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Model Fairness Comparison Across Protected Groups", fontsize=14)

# Mean predicted probabilities
for model_name in df_summary["Model"].unique():
    sub = df_summary[df_summary["Model"] == model_name]
    axes[0].bar(
        sub["Group"] + " (" + model_name + ")", sub["Mean_Prob"], label=model_name
    )
axes[0].set_ylabel("Mean Predicted Probability of Criminal")
axes[0].tick_params(axis='x', rotation=45)

# Positive prediction rate
for model_name in df_summary["Model"].unique():
    sub = df_summary[df_summary["Model"] == model_name]
    axes[1].bar(
        sub["Group"] + " (" + model_name + ")", sub["Positive_Rate"], label=model_name
    )
axes[1].set_ylabel("Predicted 'Criminal' Rate")
axes[1].tick_params(axis='x', rotation=45)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("compas_group_comparison.png", dpi=300)
plt.show()


print("\nPlot saved as: compas_group_comparison.png")

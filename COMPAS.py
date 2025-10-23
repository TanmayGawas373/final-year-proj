"""
COMPAS fairness experiment (reweighting + oversampling)

This script downloads the ProPublica COMPAS dataset, checks for bias
between racial groups (African-American vs Caucasian), trains a simple
logistic regression classifier, applies two mitigation methods (reweighting
and oversampling), and reports performance + fairness metrics.

How to run
-----------
1. Install requirements (recommended in a venv):
   pip install pandas numpy scikit-learn

2. Run in a Jupyter notebook or as a script:
   python COMPAS_fairness_reweighting_oversampling.py

Notes
-----
- The script focuses on `race` as the protected attribute and keeps only
  the two largest groups (African-American and Caucasian) for a binary
  protected-attribute experiment.
- Label used: `two_year_recid` (1 = re-arrest within two years).
- The code is intentionally simple and well-commented for learning.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# -----------------------------
# 1) Load dataset (ProPublica raw CSV)
# -----------------------------
URL = (
    "https://github.com/propublica/compas-analysis/raw/master/compas-scores-two-years.csv"
)
print(f"Reading COMPAS data from: {URL}")
df = pd.read_csv(URL)
print("Raw dataset shape:", df.shape)

# Quick peek
print(df.columns.tolist())

# -----------------------------
# 2) Basic cleanup and selection
# -----------------------------
# We'll use the label 'two_year_recid' (1 = re-arrest within 2 years)
# and focus on race as protected attribute. Keep only African-American and Caucasian
if 'two_year_recid' not in df.columns:
    raise RuntimeError("Expected column 'two_year_recid' not found in dataset")

# Filter to two races to keep it binary for clarity
keep_races = ['African-American', 'Caucasian']
df = df[df['race'].isin(keep_races)].copy()

# Drop rows with missing values in columns we'll use
cols_of_interest = ['age', 'sex', 'priors_count', 'c_charge_degree', 'race', 'two_year_recid']
df = df[cols_of_interest].dropna()

# Show group sizes and base rates (to check bias)
group_counts = df['race'].value_counts()
base_rate = df['two_year_recid'].mean()
rate_by_race = df.groupby('race')['two_year_recid'].mean()
print('\nDataset after filtering (binary race)')
print(group_counts)
print(f"Overall rearrest rate (two_year_recid): {base_rate:.3f}")
print("Rearrest rate by race:\n", rate_by_race)

# -----------------------------
# 3) Feature engineering
# -----------------------------
# Keep simple numeric features: age, priors_count
# Add simple encoding for c_charge_degree (M/F -> 0/1) and sex
X = df[['age', 'priors_count', 'c_charge_degree', 'sex', 'race', 'two_year_recid']].copy()
# encode c_charge_degree: 'F'->0 (misdemeanor), 'M'->1 (felony)
X['c_charge_degree'] = (X['c_charge_degree'] == 'F').astype(int)
# encode sex: Male=1, Female=0
X['sex'] = (X['sex'] == 'Male').astype(int)
# protected attribute A (race): make binary 1=African-American (privileged in terms of our label?), 0=Caucasian
# We'll set A=1 for African-American to measure disparities (choice is arbitrary; interpret sign accordingly)
X['A_race'] = (X['race'] == 'African-American').astype(int)

FEATURES = ['age', 'priors_count', 'c_charge_degree', 'sex']
LABEL = 'two_year_recid'
PROTECTED = 'A_race'

# Final dataframe for modeling
model_df = X[FEATURES + [LABEL, PROTECTED]].reset_index(drop=True)

# -----------------------------
# 4) Train-test split
# -----------------------------
train_df, test_df = train_test_split(model_df, test_size=0.3, random_state=42, stratify=model_df[LABEL])

X_train = train_df[FEATURES].values
y_train = train_df[LABEL].values
A_train = train_df[PROTECTED].values

X_test = test_df[FEATURES].values
y_test = test_df[LABEL].values
A_test = test_df[PROTECTED].values

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------
# 5) Helper fairness metric functions
# -----------------------------

def demographic_parity_difference(y_pred, A):
    # P(Ŷ=1 | A=1) - P(Ŷ=1 | A=0)
    p_priv = y_pred[A == 1].mean()
    p_unpriv = y_pred[A == 0].mean()
    return p_priv - p_unpriv


def tpr_difference(y_true, y_pred, A):
    def tpr(group):
        mask = (A == group)
        positives = ((y_true == 1) & mask).sum()
        if positives == 0:
            return 0.0
        tp = ((y_true == 1) & (y_pred == 1) & mask).sum()
        return tp / positives
    return tpr(1) - tpr(0)


def compute_all_metrics(y_true, y_pred, y_proba, A):
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'auc': roc_auc_score(y_true, y_proba),
        'demographic_parity_diff (A=AA - Caucasian)': demographic_parity_difference(y_pred, A),
        'tpr_diff (A=AA - Caucasian)': tpr_difference(y_true, y_pred, A)
    }

# -----------------------------
# 6) Baseline model (no mitigation)
# -----------------------------
base_clf = LogisticRegression(solver='liblinear', random_state=42)
base_clf.fit(X_train_scaled, y_train)

y_proba_base = base_clf.predict_proba(X_test_scaled)[:, 1]

y_pred_base = (y_proba_base >= 0.5).astype(int)

metrics_baseline = compute_all_metrics(y_test, y_pred_base, y_proba_base, A_test)
print('\nBaseline metrics:')
print(metrics_baseline)

# -----------------------------
# 7) Reweighting (Kamiran & Calders style)
# -----------------------------
# Compute P(A=a), P(Y=y), and P(A=a, Y=y) on training data
train = train_df.copy()
pa = train[PROTECTED].value_counts(normalize=True).to_dict()
py = train[LABEL].value_counts(normalize=True).to_dict()

p_ay = train.groupby([PROTECTED, LABEL]).size() / len(train)

# weight for each training example: w = P(A=a) * P(Y=y) / P(A=a, Y=y)
def reweighting_weights(df_train):
    weights = []
    for _, row in df_train.iterrows():
        a = int(row[PROTECTED])
        yv = int(row[LABEL])
        p_a = pa[a]
        p_y = py[yv]
        p_ay_val = p_ay.loc[a, yv]
        weights.append((p_a * p_y) / p_ay_val)
    return np.array(weights)

sample_weights = reweighting_weights(train_df)

rew_clf = LogisticRegression(solver='liblinear', random_state=42)
rew_clf.fit(X_train_scaled, y_train, sample_weight=sample_weights)

y_proba_rew = rew_clf.predict_proba(X_test_scaled)[:, 1]

y_pred_rew = (y_proba_rew >= 0.5).astype(int)
metrics_rew = compute_all_metrics(y_test, y_pred_rew, y_proba_rew, A_test)
print('\nReweighting metrics:')
print(metrics_rew)

# -----------------------------
# 8) Oversampling: random oversample joint (A, Y) cells
# -----------------------------
train_cells = train_df.groupby([PROTECTED, LABEL]).size().unstack(fill_value=0)
max_count = train_cells.values.max()

oversampled_parts = []
for a_val in train_cells.index:
    for y_val in train_cells.columns:
        sub = train_df[(train_df[PROTECTED] == a_val) & (train_df[LABEL] == y_val)]
        if len(sub) == 0:
            continue
        n_needed = max_count - len(sub)
        if n_needed > 0:
            extra = sub.sample(n_needed, replace=True, random_state=42)
            sub = pd.concat([sub, extra], axis=0)
        oversampled_parts.append(sub)

oversampled_train = pd.concat(oversampled_parts, axis=0).sample(frac=1, random_state=42).reset_index(drop=True)

X_train_os = oversampled_train[FEATURES].values
y_train_os = oversampled_train[LABEL].values

X_train_os_scaled = scaler.fit_transform(X_train_os)  # re-fit scaler on oversampled data for fairness

os_clf = LogisticRegression(solver='liblinear', random_state=42)
os_clf.fit(X_train_os_scaled, y_train_os)

# Use the original test scaler for testing - transform using original scaler (trained on original train)
X_test_scaled_for_os = scaler.transform(X_test)

y_proba_os = os_clf.predict_proba(X_test_scaled_for_os)[:, 1]

y_pred_os = (y_proba_os >= 0.5).astype(int)
metrics_os = compute_all_metrics(y_test, y_pred_os, y_proba_os, A_test)
print('\nOversampling metrics:')
print(metrics_os)

# -----------------------------
# 9) Summary table
# -----------------------------
import pandas as pd
results = pd.DataFrame({'baseline': metrics_baseline, 'reweighting': metrics_rew, 'oversampling': metrics_os}).T
cols = ['accuracy', 'precision', 'recall', 'f1', 'auc', 'demographic_parity_diff (A=AA - Caucasian)', 'tpr_diff (A=AA - Caucasian)']
results = results[cols]

print('\nSummary results:')
print(results.round(4))

# Save results to CSV
results.to_csv('compas_fairness_results.csv', index=True)
print('\nSaved results to compas_fairness_results.csv')

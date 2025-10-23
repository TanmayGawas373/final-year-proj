# train_and_save.py
"""
Train baseline model on COMPAS dataset and save artifacts for later fairness evaluation.

Files produced:
 - model_baseline.pkl
 - scaler.pkl
 - metadata.json
 - train_set.npz
 - test_set.npz

USAGE:
  python train_and_save.py
"""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# -------------- PARAMETERS --------------
CSV_PATH = Path("compas-scores-two-years.csv")  # <- download and place this file
RANDOM_STATE = 42
TEST_SIZE = 0.30
FEATURES = ['age', 'sex_bin', 'priors_count', 'charge_felony']  # used features
# ----------------------------------------

if not CSV_PATH.exists():
    raise FileNotFoundError(f"COMPAS CSV not found at {CSV_PATH}. Download 'compas-scores-two-years.csv' (ProPublica) and place it here.")

# Load
df = pd.read_csv(CSV_PATH)
# Minimal preprocessing similar to tutorial examples (educational)
df = df.dropna(subset=['two_year_recid', 'age', 'sex', 'race', 'priors_count', 'c_charge_degree'])
# Restrict to two race groups for demo (simplifies metric code)
df = df[df['race'].isin(['Caucasian', 'African-American'])].copy()

# Binary protected attr: 0 = Caucasian (privileged), 1 = African-American (unprivileged)
df['race_bin'] = (df['race'] == 'African-American').astype(int)
df['sex_bin'] = (df['sex'] == 'Male').astype(int)
df['charge_felony'] = (df['c_charge_degree'] == 'F').astype(int)

X = df[FEATURES].astype(float)
y = df['two_year_recid'].astype(int).values
prot = df['race_bin'].astype(int).values

# Train/test split (stratify by label so class distribution remains)
X_train, X_test, y_train, y_test, prot_train, prot_test = train_test_split(
    X, y, prot, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)

# Fit scaler on train and transform
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train baseline logistic regression
clf = LogisticRegression(solver='liblinear', random_state=RANDOM_STATE)
clf.fit(X_train_scaled, y_train)

# Save artifacts
joblib.dump(clf, "model_baseline.pkl")
joblib.dump(scaler, "scaler.pkl")
metadata = {
    "features": FEATURES,
    "protected_mapping": {"0": "Caucasian (priv)", "1": "African-American (unpriv)"},
    "random_state": RANDOM_STATE
}
with open("metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

# Save raw (unscaled) train/test arrays and protected attributes and labels for later re-training/evaluation
np.savez_compressed("train_set.npz", X_train=X_train.values, y_train=y_train, prot_train=prot_train)
np.savez_compressed("test_set.npz", X_test=X_test.values, y_test=y_test, prot_test=prot_test)

print("Saved artifacts:")
print(" - model_baseline.pkl")
print(" - scaler.pkl")
print(" - metadata.json")
print(" - train_set.npz")
print(" - test_set.npz")
print("\nTraining complete. Next: run evaluate_and_mitigate.py")

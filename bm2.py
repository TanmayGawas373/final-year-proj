# --- Fairness Analysis on COMPAS dataset (final clean version) ---

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score
from imblearn.over_sampling import SMOTE
from aif360.datasets import CompasDataset


# --- 1. Load dataset from GitHub ---
url = "https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv"
data = pd.read_csv(url)

# --- 2. Choose sensitive attribute & target label ---
SENSITIVE_COL = "race"
TARGET_COL = "two_year_recid"

# --- 3. Drop columns with excessive NaNs ---
data = data.dropna(axis=1, thresh=len(data) * 0.6)  # drop columns with >40% NaN

# --- 4. Handle missing values properly ---
# For numeric columns → median
for col in data.select_dtypes(include=[np.number]).columns:
    data[col] = data[col].fillna(data[col].median())

# For categorical columns → most frequent (mode)
for col in data.select_dtypes(exclude=[np.number]).columns:
    data[col] = data[col].fillna(data[col].mode()[0])

# --- 5. Encode categorical columns ---
label_encoders = {}
for col in data.columns:
    if data[col].dtype == 'object':
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col].astype(str))
        label_encoders[col] = le

# --- 6. Prepare features, labels, sensitive attribute ---
X = data.drop(columns=[SENSITIVE_COL, TARGET_COL])
A = data[SENSITIVE_COL]
Y = data[TARGET_COL]

# --- 7. Scale features ---
scaler = StandardScaler()
X = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

# --- 8. Helper fairness metrics ---
def demographic_parity_diff(y_pred, A):
    df = pd.DataFrame({'A': A, 'y_pred': y_pred})
    groups = df['A'].unique()
    if len(groups) < 2:
        return 0.0
    p_pos = [df[df['A'] == g]['y_pred'].mean() for g in groups]
    return abs(p_pos[0] - p_pos[1])

def equal_opportunity_diff(y_pred, Y, A):
    df = pd.DataFrame({'A': A, 'Y': Y, 'y_pred': y_pred})
    groups = df['A'].unique()
    if len(groups) < 2:
        return 0.0
    tpr = []
    for g in groups:
        group = df[(df['A'] == g) & (df['Y'] == 1)]
        tpr.append((group['y_pred'] == 1).mean() if len(group) else 0)
    return abs(tpr[0] - tpr[1])

# --- 9. Baseline Model ---
base_model = LogisticRegression(max_iter=2000)
base_model.fit(X, Y)
base_pred = base_model.predict(X)

base_acc = accuracy_score(Y, base_pred)
base_dp = demographic_parity_diff(base_pred, A)
base_eo = equal_opportunity_diff(base_pred, Y, A)
print(f"Baseline → Acc: {base_acc:.3f}, DP: {base_dp:.3f}, EO: {base_eo:.3f}")

# --- 10. Reweighting ---
pA = A.value_counts(normalize=True)
pY = Y.value_counts(normalize=True)
pAY = data.groupby([SENSITIVE_COL, TARGET_COL]).size() / len(data)
weights = data.apply(lambda r: (pA[r[SENSITIVE_COL]] * pY[r[TARGET_COL]]) / pAY[r[SENSITIVE_COL], r[TARGET_COL]], axis=1)

rw_model = LogisticRegression(max_iter=2000)
rw_model.fit(X, Y, sample_weight=weights)
rw_pred = rw_model.predict(X)

rw_acc = accuracy_score(Y, rw_pred)
rw_dp = demographic_parity_diff(rw_pred, A)
rw_eo = equal_opportunity_diff(rw_pred, Y, A)
print(f"Reweighting → Acc: {rw_acc:.3f}, DP: {rw_dp:.3f}, EO: {rw_eo:.3f}")

# --- 11. SMOTE Oversampling ---
smote = SMOTE(random_state=42)
XA = X.copy()
XA['A'] = A.values
XA_sm, Y_sm = smote.fit_resample(XA, Y)
A_sm = XA_sm['A']
X_sm = XA_sm.drop(columns=['A'])

sm_model = LogisticRegression(max_iter=2000)
sm_model.fit(X_sm, Y_sm)
sm_pred = sm_model.predict(X)

sm_acc = accuracy_score(Y, sm_pred)
sm_dp = demographic_parity_diff(sm_pred, A)
sm_eo = equal_opportunity_diff(sm_pred, Y, A)
print(f"SMOTE → Acc: {sm_acc:.3f}, DP: {sm_dp:.3f}, EO: {sm_eo:.3f}")

# --- 12. Threshold Optimization ---
th_model = LogisticRegression(max_iter=2000)
th_model.fit(X, Y)
probs = th_model.predict_proba(X)[:, 1]

thresholds = np.linspace(0.1, 0.9, 50)
fairness_scores = []
for t in thresholds:
    pred = (probs >= t).astype(int)
    dp = demographic_parity_diff(pred, A)
    eo = equal_opportunity_diff(pred, Y, A)
    fairness_scores.append((t, (dp + eo) / 2))

best_t = min(fairness_scores, key=lambda x: x[1])[0]
th_pred = (probs >= best_t).astype(int)

th_acc = accuracy_score(Y, th_pred)
th_dp = demographic_parity_diff(th_pred, A)
th_eo = equal_opportunity_diff(th_pred, Y, A)
print(f"Threshold Opt (t={best_t:.2f}) → Acc: {th_acc:.3f}, DP: {th_dp:.3f}, EO: {th_eo:.3f}")

# --- 13. Visualization ---
methods = ['Baseline', 'Reweighting', 'SMOTE', 'Threshold Opt']
dp_values = [base_dp, rw_dp, sm_dp, th_dp]
eo_values = [base_eo, rw_eo, sm_eo, th_eo]

plt.figure(figsize=(8, 5))
bar_width = 0.35
x = np.arange(len(methods))
plt.bar(x, dp_values, bar_width, label='DP Diff', alpha=0.7)
plt.bar(x + bar_width, eo_values, bar_width, label='EO Diff', alpha=0.7)
plt.xticks(x + bar_width / 2, methods, rotation=20)
plt.ylabel('Fairness Metric Value')
plt.title('Fairness Comparison on COMPAS Dataset')
plt.legend()
plt.tight_layout()
plt.savefig("fairness_compas_methods.png", dpi=300)
plt.show()

print("✅ Fairness comparison plot saved as: fairness_compas_methods.png")

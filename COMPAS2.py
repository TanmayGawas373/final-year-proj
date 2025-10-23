"""
COMPAS Fairness Mitigations: Threshold Optimizer & Adversarial Debiasing

This script loads the COMPAS dataset and applies two advanced fairness methods:
1) ThresholdOptimizer (Fairlearn) — post-processing
2) AdversarialDebiasing (AIF360) — in-processing

Install dependencies:
  pip install pandas numpy scikit-learn fairlearn aif360

Usage:
  python compas_fairness_advanced.py
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Fairlearn for post-processing
from fairlearn.postprocessing import ThresholdOptimizer
from fairlearn.metrics import demographic_parity_difference, MetricFrame

# AIF360 for adversarial debiasing
from aif360.sklearn.inprocessing import AdversarialDebiasing

# 1) Load and preprocess COMPAS data
URL = "https://github.com/propublica/compas-analysis/raw/master/compas-scores-two-years.csv"
df = pd.read_csv(URL)

# Filter to African-American and Caucasian, keep relevant columns
keep = df['race'].isin(['African-American', 'Caucasian'])
cols = ['age', 'priors_count', 'c_charge_degree', 'sex', 'race', 'two_year_recid']
df = df[keep & df[cols].notnull().all(axis=1)][cols].copy()

# Encode categorical variables
df['c_charge_degree'] = (df['c_charge_degree'] == 'F').astype(int)
df['sex'] = (df['sex'] == 'Male').astype(int)
df['A'] = (df['race'] == 'African-American').astype(int)  # Protected attribute: 1 = African-American

FEATURES = ['age', 'priors_count', 'c_charge_degree', 'sex']
LABEL = 'two_year_recid'
PROTECTED = 'A'

X = df[FEATURES]
y = df[LABEL]
A = df[PROTECTED]

X_train, X_test, y_train, y_test, A_train, A_test = train_test_split(
    X, y, A, test_size=0.3, random_state=42, stratify=y)

scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)

# Fairness metrics function
def fairness_metrics(y_true, y_pred, A):
    metric_frame = MetricFrame(
        metrics={
            'accuracy': accuracy_score,
            'precision': precision_score,
            'recall': recall_score,
            'f1': f1_score
        },
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=A
    )
    dp_diff = demographic_parity_difference(y_true, y_pred, sensitive_features=A)

    # Compute TPR per group (recall per group)
    tpr_by_group = MetricFrame(
        metrics=recall_score,
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=A
    ).by_group
    tpr_diff = tpr_by_group.max() - tpr_by_group.min()

    return metric_frame.overall, dp_diff, tpr_diff

# 2) Train base logistic regression
clf = LogisticRegression(solver='liblinear', random_state=42).fit(X_train_s, y_train)
y_pred_base = clf.predict(X_test_s)
base_metrics, dp_base, tpr_base = fairness_metrics(y_test, y_pred_base, A_test)

# 3) Apply ThresholdOptimizer (post-processing), enforce demographic parity
to = ThresholdOptimizer(
    estimator=clf,
    constraints='demographic_parity',
    objective='accuracy_score',
    predict_method='predict_proba'
)
to.fit(X_train_s, y_train, sensitive_features=A_train)
y_pred_post = to.predict(X_test_s, sensitive_features=A_test)
post_metrics, dp_post, tpr_post = fairness_metrics(y_test, y_pred_post, A_test)

# 4) Adversarial Debiasing (AIF360)
adv = AdversarialDebiasing(
    prot_attr='A',
    adversary_loss_weight=0.1,
    num_epochs=50,
    batch_size=128,
    debias=True,
    random_state=42
)
adv.fit(X_train_s, y_train, A_train)
y_pred_adv = adv.predict(X_test_s)
adv_metrics, dp_adv, tpr_adv = fairness_metrics(y_test, y_pred_adv, A_test)

# 5) Summary print
print(" * Baseline    — acc:", base_metrics['accuracy'], "DP diff:", dp_base, "TPR diff:", tpr_base)
print(" * Post-proc (Threshold Optimizer) — acc:", post_metrics['accuracy'], "DP diff:", dp_post, "TPR diff:", tpr_post)
print(" * Adversarial Debiasing — acc:", adv_metrics['accuracy'], "DP diff:", dp_adv, "TPR diff:", tpr_adv)

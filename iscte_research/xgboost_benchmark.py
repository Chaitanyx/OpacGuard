"""
iscte_research/xgboost_benchmark.py

This script addresses Part 5 of the ISCTE Extensions: Transition to Advanced Gradient Boosting.
While simpler models (like Logistic Regression or standard Trees) are good for baselines, 
enterprise banks almost universally use Gradient Boosting algorithms (like XGBoost or LightGBM)
because they handle non-linear relationships natively without extensive transformations.

This script benchmarks the current model against an XGBoost pipeline and outputs
a comparative ROC-AUC score, which is the standard evaluation metric for credit risk in academia.
"""

import sys
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from load_data import load_german_credit
    from preprocessing import build_preprocessor
except ImportError:
    print("Ensure you run this from the project root.")
    sys.exit(1)

try:
    from xgboost import XGBClassifier
except ImportError:
    print("Missing library. Please run: pip install xgboost")
    sys.exit(1)

def run_benchmark():
    print("=========================================================")
    print("🚀 OpacGuard: Gradient Boosting (XGBoost) Benchmark    🚀")
    print("=========================================================\n")
    
    print("[1] Loading German Credit Dataset...")
    df = load_german_credit()
    X = df.drop(columns="target")
    y = df["target"]
    
    print("[2] Building ML Pipelines...")
    preprocessor = build_preprocessor()
    
    # Pipeline 1: Standard Academic Baseline (Logistic Regression)
    baseline_pipeline = Pipeline([
        ('pre', preprocessor),
        ('clf', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42))
    ])
    
    # Pipeline 2: Enterprise Standard (XGBoost)
    # scale_pos_weight is used to handle imbalanced bad-credit/good-credit ratios
    xgb_pipeline = Pipeline([
        ('pre', preprocessor),
        ('clf', XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=4,
            use_label_encoder=False,
            eval_metric='logloss',
            scale_pos_weight=2.0,  # approximate ratio of good:bad loans
            random_state=42
        ))
    ])
    
    print("[3] Performing 5-Fold Stratified Cross-Validation (Metric: ROC-AUC)...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    baseline_scores = cross_val_score(baseline_pipeline, X, y, cv=cv, scoring='roc_auc', n_jobs=-1)
    xgb_scores = cross_val_score(xgb_pipeline, X, y, cv=cv, scoring='roc_auc', n_jobs=-1)
    
    base_mean, base_std = np.mean(baseline_scores), np.std(baseline_scores)
    xgb_mean, xgb_std = np.mean(xgb_scores), np.std(xgb_scores)
    
    print("\n--- Benchmarking Results ---")
    print(f"Baseline (Logistic Regression) ROC-AUC : {base_mean:.4f} (± {base_std:.4f})")
    print(f"Advanced (XGBoost) ROC-AUC             : {xgb_mean:.4f} (± {xgb_std:.4f})")
    
    print("\n[4] Academic Conclusion for ISCTE Paper:")
    if xgb_mean > base_mean:
        diff = (xgb_mean - base_mean) * 100
        print(f"✅ XGBoost outperforms the baseline by {diff:.2f}% in Area Under the Curve.")
        print("   This proves why boosting frameworks are the industry standard for tabular credit lending,")
        print("   as they capture complex non-linear risk patterns (like specific age + loan amount interactions)")
        print("   without manual feature creation.")
    else:
        print("   XGBoost performance is similar to baseline. Hyperparameter tuning (GridSearchCV) is the next suggested step.")

    # Save to report
    out_dir = "results"
    os.makedirs(out_dir, exist_ok=True)
    report_file = os.path.join(out_dir, "xgboost_benchmark.txt")
    with open(report_file, "w") as f:
        f.write(f"Baseline ROC-AUC: {base_mean:.4f}\n")
        f.write(f"XGBoost ROC-AUC: {xgb_mean:.4f}\n")
    print(f"\nSaved benchmark record to {report_file}")

if __name__ == "__main__":
    run_benchmark()
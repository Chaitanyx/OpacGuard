"""
iscte_research/fairness_audit.py

This script mathematically tests the credit risk model for algorithmic bias
using the 'fairlearn' library. This is crucial for verifying ECOA and GDPR
compliance for the ISCTE research paper.
"""
import sys
import os
import pandas as pd
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from load_data import load_german_credit
    from model_artifact import load_model_artifact
except ImportError:
    print("Ensure you run this terminal from the project root or adjust PYTHONPATH.")
    sys.exit(1)

try:
    from fairlearn.metrics import demographic_parity_difference, demographic_parity_ratio
except ImportError:
    print("Missing library. Please run: pip install fairlearn")
    sys.exit(1)

def run_audit():
    print("==============================================")
    print("⚖️   OpacGuard: Model Fairness & Bias Audit   ⚖️")
    print("==============================================\n")
    
    # 1. Load Data
    print("[1] Loading Data...")
    df = load_german_credit()
    X = df.drop(columns="target")
    y_true = df["target"] # 0 = Good, 1 = Bad
    
    # Define Sensitive Attribute (Age < 25 typically faces bias in credit)
    # We will encode: 1 if Young (< 25), 0 if Older (>= 25)
    sensitive_features = (df["Age_in_years"] < 25).astype(int)
    
    # 2. Load Model
    print("[2] Loading Model...")
    pipeline, _ = load_model_artifact()
    y_pred = pipeline.predict(X)
    
    # 3. Calculate Demographics
    young_count = sensitive_features.sum()
    old_count = len(sensitive_features) - young_count
    print(f"    Total Applicants: {len(X)} (Young: {young_count}, Older: {old_count})")
    
    # Note: Target 0 means "Good Credit" (Approval). Let's convert to Approval Rate (where pred == 0 is positive)
    approved_pred = (y_pred == 0).astype(int)
    
    # 4. Compute Fairness Metrics
    print("\n[3] Calculating Disparate Impact (Demographic Parity)...")
    
    # Calculate difference and ratio
    dp_diff = demographic_parity_difference(
        y_true=y_true, 
        y_pred=approved_pred, 
        sensitive_features=sensitive_features
    )
    
    dp_ratio = demographic_parity_ratio(
        y_true=y_true, 
        y_pred=approved_pred, 
        sensitive_features=sensitive_features
    )
    
    # Approval rates by group
    rate_young = approved_pred[sensitive_features == 1].mean()
    rate_old = approved_pred[sensitive_features == 0].mean()
    
    print(f"  • Approval Rate (Age >= 25) : {rate_old:.1%}")
    print(f"  • Approval Rate (Age < 25)  : {rate_young:.1%}")
    print(f"  • Demographic Parity Diff   : {dp_diff:.3f} (Ideal is closer to 0.0)")
    print(f"  • Demographic Parity Ratio  : {dp_ratio:.3f} (Ideal is between 0.8 and 1.25)")
    
    print("\n[4] Conclusion for ISCTE Paper:")
    if 0.8 <= dp_ratio <= 1.25:
        print("  ✅ The model passes the standard 80% rule (four-fifths rule). Bias is within acceptable limits.")
    else:
        print("  ⚠️ The model shows signs of Disparate Impact. Bias mitigation techniques (like Reweighing or Exponentiated Gradient Reduction) are recommended for deployment.")

if __name__ == "__main__":
    run_audit()
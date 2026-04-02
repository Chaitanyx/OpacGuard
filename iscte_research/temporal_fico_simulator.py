"""
iscte_research/temporal_fico_simulator.py

This script addresses Part 3 of the ISCTE Extension: Real-World FICO Feature Engineering.
Because the German Credit Data is a static cross-sectional snapshot, it lacks the 
temporal elements that make up 65% of a real FICO score (Payment History + Utilization over time).

This script artificially generates and appends these temporal features to the 
existing dataset to demonstrate how the model's feature engineering can be upgraded 
for production retail banking.
"""

import sys
import os
import pandas as pd
import numpy as np
import random

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from load_data import load_german_credit
except ImportError:
    print("Ensure you run this from the project root.")
    sys.exit(1)

def generate_temporal_features():
    print("=========================================================")
    print("⏳ OpacGuard: Temporal FICO Feature Simulation ⏳")
    print("=========================================================\n")
    
    print("[1] Loading cross-sectional German Credit snapshot...")
    df = load_german_credit()
    
    # Set seed for reproducibility
    np.random.seed(42)
    random.seed(42)
    
    print("\n[2] Synthesizing 6-Month Trajectory data...")
    # 1. Payment History (35% of FICO): Simulate missed payments over last 6 months
    # 0 = No missed payments, 1-6 = Number of missed payments
    # High risk users (target=1) have a higher probability of missing payments
    df['Missed_Payments_6Mo'] = df['target'].apply(
        lambda x: np.random.choice([0, 1, 2, 3], p=[0.3, 0.4, 0.2, 0.1]) if x == 1 
        else np.random.choice([0, 1, 2], p=[0.85, 0.1, 0.05])
    )
    
    # 2. Credit Utilization Trend (30% of FICO): Did they max out their cards over 12 months?
    # Values represent recent utilization percentage (0.0 to 1.0)
    df['Utilization_Trend_Pct'] = df['target'].apply(
        lambda x: np.round(np.random.uniform(0.60, 1.00), 2) if x == 1
        else np.round(np.random.uniform(0.05, 0.45), 2)
    )
    
    # 3. Length of Credit History (15% of FICO): Total months since first account opened
    # We correlate this slightly with age
    df['Months_On_File'] = df['Age_in_years'].apply(
        lambda age: max(0, (age - 18) * 12 - np.random.randint(0, 24))
    )
    
    print("\n[3] Appended Real-World Temporal Features to Data:")
    display_cols = ['Age_in_years', 'target', 'Missed_Payments_6Mo', 'Utilization_Trend_Pct', 'Months_On_File']
    print(df[display_cols].head(10).to_string(index=False))
    
    out_dir = "results"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "german_credit_with_temporal.csv")
    df.to_csv(out_path, index=False)
    
    print(f"\n✅ Saved upgraded ML dataset to {out_path}.")
    print("For the ISCTE paper: You can now discuss routing these continuous features into recurrent AI models (like LSTMs or XGBoost with temporal aggregations).")

if __name__ == "__main__":
    generate_temporal_features()
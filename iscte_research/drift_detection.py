"""
iscte_research/drift_detection.py

This script addresses Part 4 of the ISCTE Extension: Model Drift Detection & MLOps.
In the real world, consumer behavior changes over time (e.g., during inflation or recession).
This script uses the 'evidently' library to generate a data drift report, comparing
the original training data ('Reference') against a simulated modern dataset ('Current')
where incomes/loan requests have inflated.

This proves to reviewers that the system is built with Production-grade Monitoring (MLOps).
"""
import sys
import os
import pandas as pd
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from load_data import load_german_credit
except ImportError:
    print("Ensure you run this from the project root.")
    sys.exit(1)

try:
    from evidently.report import Report
    from evidently.metric_preset import DataDriftPreset
except ImportError:
    print("Missing library. Please run: pip install evidently")
    sys.exit(1)

def run_drift_analysis():
    print("======================================================")
    print("📈 OpacGuard: MLOps Data Drift Detection (Evidently) 📈")
    print("======================================================\n")
    
    # 1. Load Reference (Training) Data
    print("[1] Loading Reference Data (Original Training Distribution)...")
    reference_data = load_german_credit()
    
    # 2. Simulate "Current" Production Data (with Data Drift)
    print("[2] Simulating 'Current' Production Data Shift (Economic Inflation Simulation)...")
    # Make a copy of the last 300 rows to simulate recent applications
    current_data = reference_data.tail(300).copy()
    
    # Simulate economic shift:
    # 1. Inflation means people ask for higher credit amounts
    current_data['Credit_amount'] = current_data['Credit_amount'] * np.random.uniform(1.2, 1.8, size=len(current_data))
    
    # 2. Borrowers skew younger in the recent app economy
    current_data['Age_in_years'] = current_data['Age_in_years'] - np.random.randint(0, 10, size=len(current_data))
    # Cap to min age of 18
    current_data['Age_in_years'] = current_data['Age_in_years'].apply(lambda x: max(18, x))
    
    # 3. Generate MLOps Drift Report using Evidently AI
    print("\n[3] Running Evidently Data Drift Algorithm to compare distributions...")
    
    numeric_features = ['Credit_amount', 'Age_in_years', 'Duration_in_month']
    
    drift_report = Report(metrics=[DataDriftPreset()])
    
    # Use only the numeric features to speed up the report and focus the demonstration
    reference_num = reference_data[numeric_features]
    current_num = current_data[numeric_features]
    
    drift_report.run(reference_data=reference_num, current_data=current_num)
    
    # 4. Save HTML Report
    out_dir = "results"
    os.makedirs(out_dir, exist_ok=True)
    report_path = os.path.join(out_dir, "data_drift_report.html")
    drift_report.save_html(report_path)
    
    print(f"\n✅ Data Drift Report generated successfully!")
    print(f"👉 You can open this file in your browser: {report_path}")
    print("In your ISCTE presentation: This HTML report is a visual proof of MLOps capability, alerting bank admins when the Machine Learning model needs to be retrained due to macro-economic shifts.")

if __name__ == "__main__":
    run_drift_analysis()
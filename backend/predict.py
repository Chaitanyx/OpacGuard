import sys
import os
import pandas as pd

# Fix import path (so Python can find load_data.py)
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from load_data import columns as RAW_COLUMNS
from model_artifact import load_model_artifact

# Load trained model
model, model_path = load_model_artifact()

# Get column names from the training dataset
df_template = [column for column in RAW_COLUMNS if column != "Credit_risk"]

# Default sample (safe fallback values)
sample = {
    "Status_of_existing_checking_account": "A11",
    "Duration_in_month": 24,
    "Credit_history": "A34",
    "Purpose": "A43",
    "Credit_amount": 2000,
    "Savings_account/bonds": "A65",
    "Present_employment_since": "A75",
    "Installment_rate_in_percentage_of_disposable_income": 2,
    "Personal_status_and_sex": "A93",
    "Other_debtors/guarantors": "A101",
    "Present_residence_since": 3,
    "Property": "A121",
    "Age_in_years": 30,
    "Other_installment_plans": "A143",
    "Housing": "A152",
    "Number_of_existing_credits_at_this_bank": 1,
    "Job": "A173",
    "Number_of_people_being_liable_to_provide_maintenance_for": 1,
    "Telephone": "A192",
    "Foreign_worker": "A201"
}

print("=== Credit Risk Prediction ===")
print(f"Using model: {model_path}")

# Let user input values interactively
for col in sample.keys():
    user_in = input(f"Enter {col} (default={sample[col]}): ").strip()
    if user_in:  # if user typed something
        # Try to cast numeric values to int/float
        if col in [
            "Duration_in_month",
            "Credit_amount",
            "Installment_rate_in_percentage_of_disposable_income",
            "Present_residence_since",
            "Age_in_years",
            "Number_of_existing_credits_at_this_bank",
            "Number_of_people_being_liable_to_provide_maintenance_for",
        ]:
            try:
                sample[col] = int(user_in)
            except ValueError:
                print(f"⚠️ Invalid number, using default {sample[col]}")
        else:
            sample[col] = user_in

# Convert to DataFrame
df = pd.DataFrame([sample])
df = df.reindex(columns=df_template, fill_value=0)

# Predict
prediction = model.predict(df)[0]
proba = model.predict_proba(df)[0][1]  # probability of "bad credit"

print("\n📊 Results:")
print(f"Prediction: {'Good Credit (0)' if prediction == 0 else 'Bad Credit (1)'}")
print(f"Risk Probability (bad credit): {proba:.2f}")
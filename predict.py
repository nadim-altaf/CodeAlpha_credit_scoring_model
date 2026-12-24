import joblib
import pandas as pd

from features import add_features

applicant = {
    "checking_balance": "1 - 200 DM",
    "months_loan_duration": 24,
    "credit_history": "repaid",
    "purpose": "car (new)",
    "amount": 3000,
    "savings_balance": "101 - 500 DM",
    "employment_length": "1 - 4 yrs",
    "installment_rate": 2,
    "other_debtors": "none",
    "residence_history": 2,
    "property": "other",
    "age": 30,
    "installment_plan": "none",
    "housing": "rent",
    "existing_credits": 1,
    "dependents": 1,
    "telephone": "yes",
    "job": "skilled employee",
}

model = joblib.load("model.joblib")  # created by train.py
risk = model.predict_proba(add_features(pd.DataFrame([applicant])))[0, 1]
print(f"risk score: {risk:.2f}")
print("decision:", "high risk" if risk >= 0.5 else "low risk")

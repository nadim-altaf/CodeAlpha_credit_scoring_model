import json
import sys

import joblib
import pandas as pd

from features import add_features

# used when no json file is given
applicant = {
    "checking_balance": "0 to 200 DM",
    "months_loan_duration": 24,
    "credit_history": "no credits taken or all paid back",
    "purpose": "car (used)",
    "amount": 3000,
    "savings_balance": "100 to 500 DM",
    "employment_length": "1 - 4 yrs",
    "installment_rate": "25% to 35%",
    "other_debtors": "none",
    "residence_history": 2,
    "property": "car or other",
    "age": 30,
    "installment_plan": "none",
    "housing": "rented",
    "existing_credits": 1,
    "dependents": "0 to 2",
    "telephone": "yes",
    "job": "skilled employee",
}


def score(applicant, saved):
    """Return the risk and how much each answer moved it."""
    typical = {k: saved["typical"][k] for k in applicant}
    # first row is the applicant, then one row per field swapped for the typical value
    rows = [applicant] + [{**applicant, k: typical[k]} for k in applicant]
    probs = saved["model"].predict_proba(add_features(pd.DataFrame(rows)))[:, 1]
    effects = {k: probs[0] - p for k, p in zip(applicant, probs[1:])}
    return probs[0], effects


def main():
    data = applicant
    if len(sys.argv) > 1:
        with open(sys.argv[1]) as f:
            data = json.load(f)

    saved = joblib.load("model.joblib")  # created by train.py
    risk, effects = score(data, saved)
    print(f"chance of default: {risk:.0%}")
    print(f"threshold: {saved['threshold']:.0%}")
    print("decision:", "high risk" if risk >= saved["threshold"] else "low risk")

    print("\nmain factors (compared with a typical applicant):")
    for name, effect in sorted(effects.items(), key=lambda e: -abs(e[1]))[:4]:
        if abs(effect) >= 0.005:
            print(f"  {name} = {data[name]}: {'raises' if effect > 0 else 'lowers'} risk "
                  f"by {abs(effect) * 100:.0f} points")


if __name__ == "__main__":
    main()

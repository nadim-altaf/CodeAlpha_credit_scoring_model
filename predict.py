import json
import sys

import joblib
import pandas as pd

from features import add_features, load_raw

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


def score_many(table, saved):
    """Score a table of applicants, one per row."""
    missing = [c for c in applicant if c not in table.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    if table.empty:
        raise ValueError("The file has no rows.")

    data = table[list(applicant)].copy()
    known = load_raw()
    for name, example in applicant.items():
        if isinstance(example, str):
            bad = ~data[name].isin(known[name])
        else:
            data[name] = pd.to_numeric(data[name], errors="coerce")
            bad = ~data[name].between(known[name].min(), known[name].max())
        if bad.any():
            row = bad.to_numpy().argmax()
            raise ValueError(f"Row {row + 1}: invalid value in {name}: {table[name].iloc[row]}")

    risk = saved["model"].predict_proba(add_features(data))[:, 1]
    result = table.copy()
    result["chance_of_default"] = risk.round(3)
    result["decision"] = ["high risk" if r >= saved["threshold"] else "low risk" for r in risk]
    return result


def loan_options(applicant, saved):
    """Risk for the same person with other loan amounts and durations."""
    known = load_raw()
    rows = []
    for share in (0.5, 0.75, 1.0):
        for months in (12, 24, 36):
            amount = max(int(applicant["amount"] * share), int(known["amount"].min()))
            rows.append({**applicant, "amount": amount, "months_loan_duration": months})
    return score_many(pd.DataFrame(rows), saved)


def make_report(applicant, risk, effects, threshold):
    """Plain text summary of one decision."""
    lines = ["Credit risk report", "",
             f"Chance of default: {risk:.0%}",
             f"Cut-off: {threshold:.0%}",
             f"Decision: {'high risk' if risk >= threshold else 'low risk'}", "",
             "Effect of each answer compared with a typical applicant (percentage points):"]
    for name, effect in sorted(effects.items(), key=lambda e: -abs(e[1])):
        lines.append(f"  {name.replace('_', ' ')}: {applicant[name]} ({effect * 100:+.1f})")
    return "\n".join(lines) + "\n"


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

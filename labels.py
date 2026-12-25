"""Correct labels for the German credit file.

The commonly shared version of this data has wrong descriptions for several codes.
The fixes follow U. Groemping, "South German Credit Data: Correcting a Widely Used
Data Set" (2019). Only the labels change; the underlying codes stay the same.
"""

FIXES = {
    "checking_balance": {
        "< 0 DM": "no checking account",
        "1 - 200 DM": "below 0 DM",
        "> 200 DM": "0 to 200 DM",
        "unknown": "200 DM or more / salary account",
    },
    "credit_history": {
        "fully repaid": "delayed payments in the past",
        "fully repaid this bank": "critical account or credits elsewhere",
        "repaid": "no credits taken or all paid back",
        "delayed": "existing credits paid on time so far",
        "critical": "all credits at this bank paid back",
    },
    "purpose": {
        "car (new)": "other",
        "car (used)": "car (new)",
        "furniture": "car (used)",
        "radio/tv": "furniture or equipment",
        "domestic appliances": "radio or television",
        "repairs": "domestic appliances",
        "education": "repairs",
        "retraining": "vacation",
        "business": "retraining",
        "others": "business",
    },
    "savings_balance": {
        "unknown": "1000 DM or more",
        "< 100 DM": "no savings account or unknown",
        "101 - 500 DM": "below 100 DM",
        "501 - 1000 DM": "100 to 500 DM",
        "> 1000 DM": "500 to 1000 DM",
    },
    "installment_rate": {1: "35% or more", 2: "25% to 35%", 3: "20% to 25%", 4: "below 20%"},
    "property": {
        "real estate": "no property or unknown",
        "building society savings": "car or other",
        "other": "savings agreement or life insurance",
        "unknown/none": "real estate",
    },
    "housing": {"rent": "free housing", "own": "rented", "for free": "own home"},
    "installment_plan": {"bank": "bank", "stores": "stores", "none": "none"},
    "dependents": {1: "0 to 2", 2: "3 or more"},
    # spelling only
    "job": {
        "unemployed non-resident": "unemployed non-resident",
        "unskilled resident": "unskilled resident",
        "skilled employee": "skilled employee",
        "mangement self-employed": "management or self-employed",
    },
}


def fix_labels(df):
    df = df.copy()
    for column, mapping in FIXES.items():
        df[column] = df[column].map(mapping)
    return df

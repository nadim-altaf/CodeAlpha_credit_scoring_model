import pandas as pd

from labels import fix_labels

# sex, marital status and nationality should not decide who gets credit
DROP_COLS = ["personal_status", "foreign_worker"]

BURDEN_LEVEL = {"below 20%": 1, "20% to 25%": 2, "25% to 35%": 3, "35% or more": 4}


def load_raw(path="data/credit.csv"):
    return fix_labels(pd.read_csv(path))


def load_data(path="data/credit.csv"):
    df = load_raw(path)
    y = (df.pop("default") == 2).astype(int)  # 1 = bad credit
    return add_features(df), y


def add_features(df):
    df = df.copy()
    df["monthly_payment"] = df["amount"] / df["months_loan_duration"]
    # instalment share of income, scaled by the number of credits held
    df["debt_burden"] = df["installment_rate"].map(BURDEN_LEVEL) * df["existing_credits"]
    df["past_payment_problem"] = df["credit_history"].isin(
        ["delayed payments in the past", "critical account or credits elsewhere"]).astype(int)
    df["low_savings"] = df["savings_balance"].isin(
        ["no savings account or unknown", "below 100 DM"]).astype(int)
    df["overdrawn"] = (df["checking_balance"] == "below 0 DM").astype(int)
    df["other_debt_plan"] = (df["installment_plan"] != "none").astype(int)
    df["stable_job"] = df["employment_length"].isin(["4 - 7 yrs", "> 7 yrs"]).astype(int)
    return df.drop(columns=DROP_COLS, errors="ignore")

import pandas as pd

# sex, marital status and nationality should not decide who gets credit
DROP_COLS = ["personal_status", "foreign_worker"]


def load_data(path="data/credit.csv"):
    df = pd.read_csv(path)
    y = (df.pop("default") == 2).astype(int)  # 1 = bad credit
    return add_features(df), y


def add_features(df):
    df = df.copy()
    df["monthly_payment"] = df["amount"] / df["months_loan_duration"]
    df["amount_per_dependent"] = df["amount"] / df["dependents"]
    # installment_rate is the payment as a share of disposable income (1 to 4)
    df["debt_burden"] = df["installment_rate"] * df["existing_credits"]
    df["bad_history"] = df["credit_history"].isin(["delayed", "critical"]).astype(int)
    df["no_savings"] = df["savings_balance"].isin(["< 100 DM", "unknown"]).astype(int)
    df["overdrawn"] = (df["checking_balance"] == "< 0 DM").astype(int)
    return df.drop(columns=DROP_COLS, errors="ignore")

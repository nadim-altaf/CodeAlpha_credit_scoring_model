import os

import altair as alt
import joblib
import pandas as pd
import streamlit as st

import train
from features import add_features, load_raw
from predict import applicant, loan_options, make_report, score, score_many

st.set_page_config(page_title="Credit Scoring", page_icon="💳", layout="wide")

LABELS = {
    "amount": "Loan amount (DM)",
    "months_loan_duration": "Duration (months)",
    "purpose": "Purpose",
    "installment_rate": "Instalment as share of disposable income",
    "other_debtors": "Co-applicant or guarantor",
    "checking_balance": "Checking account",
    "savings_balance": "Savings",
    "existing_credits": "Credits at this bank",
    "installment_plan": "Other instalment plans",
    "property": "Most valuable property",
    "housing": "Housing",
    "credit_history": "Credit history",
    "employment_length": "Time in current job",
    "job": "Job type",
    "residence_history": "Time at current address",
    "age": "Age",
    "dependents": "Dependents",
    "telephone": "Registered telephone",
}
CODES = {
    "existing_credits": {1: "1", 2: "2 to 3", 3: "4 to 5", 4: "6 or more"},
    "residence_history": {1: "under 1 year", 2: "1 to 4 years", 3: "4 to 7 years",
                          4: "7 years or more"},
}
GROUPS = {
    "Loan request": ["amount", "months_loan_duration", "purpose", "installment_rate",
                     "other_debtors"],
    "Money and debts": ["checking_balance", "savings_balance", "existing_credits",
                        "installment_plan", "property", "housing"],
    "History and profile": ["credit_history", "employment_length", "job",
                            "residence_history", "age", "dependents", "telephone"],
}


@st.cache_resource(show_spinner="Training the models, this takes a minute...")
def load_model():
    if not all(map(os.path.exists, ["model.joblib", "results/fairness.csv"])):
        train.main()
    return joblib.load("model.joblib")


@st.cache_data
def load_applicants():
    return load_raw()


def widget(column, name, data):
    default = applicant[name]
    label = LABELS[name]
    if name in CODES:
        return column.selectbox(label, list(CODES[name]), index=default - 1,
                                format_func=CODES[name].get)
    if isinstance(default, str):
        options = sorted(data[name].unique())
        return column.selectbox(label, options, index=options.index(default))
    return column.number_input(label, int(data[name].min()), int(data[name].max()), default)


def bar_chart(frame, x, y, x_title):
    chart = alt.Chart(frame).mark_bar(color="#1f5eff", cornerRadiusEnd=4).encode(
        x=alt.X(x, title=x_title), y=alt.Y(y, title=None, sort=None,
                                           axis=alt.Axis(labelLimit=320)))
    st.altair_chart(chart, width="stretch")


def assess_tab(saved, data):
    with st.form("applicant"):
        answers = {}
        for column, (title, names) in zip(st.columns(3), GROUPS.items()):
            column.subheader(title)
            for name in names:
                answers[name] = widget(column, name, data)
        submitted = st.form_submit_button("Check creditworthiness", type="primary",
                                          width="stretch")
    if not submitted:
        return

    answers = {name: answers[name] for name in applicant}
    risk, effects = score(answers, saved)
    threshold = saved["threshold"]

    st.divider()
    left, right = st.columns([1, 2])
    with left:
        st.metric("Chance of default", f"{risk:.0%}")
        st.progress(float(risk))
        if risk >= threshold:
            st.error("**High risk**: review before approving")
        else:
            st.success("**Low risk**: creditworthy")
        st.caption(f"Applications at {threshold:.0%} or above are marked high risk.")
        built = add_features(pd.DataFrame([answers])).iloc[0]
        st.markdown(f"**Monthly repayment:** {built['monthly_payment']:,.0f} DM")
        st.download_button("Download report", make_report(answers, risk, effects, threshold),
                           "credit_report.txt", on_click="ignore")
    with right:
        st.markdown("**What moved this result**")
        top = pd.Series(effects).sort_values(key=abs, ascending=False).head(6)
        frame = pd.DataFrame({"factor": [LABELS[n] for n in top.index],
                              "points": top.values * 100})
        chart = alt.Chart(frame).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("points", title="change in risk (percentage points)"),
            y=alt.Y("factor", title=None, sort=None, axis=alt.Axis(labelLimit=320)),
            color=alt.condition("datum.points > 0", alt.value("#d64545"),
                                alt.value("#2e9e6b")))
        st.altair_chart(chart, width="stretch")
        st.caption("Red raises risk, green lowers it, compared with a typical applicant.")

    st.markdown("**Other loan terms for this applicant**")
    options = loan_options(answers, saved)
    options["monthly"] = options["amount"] / options["months_loan_duration"]
    options = options[["amount", "months_loan_duration", "monthly", "chance_of_default",
                       "decision"]]
    options["chance_of_default"] *= 100
    st.dataframe(options, hide_index=True, width="stretch", column_config={
        "amount": st.column_config.NumberColumn("Loan amount (DM)"),
        "months_loan_duration": st.column_config.NumberColumn("Months"),
        "monthly": st.column_config.NumberColumn("Monthly repayment (DM)", format="%.0f"),
        "chance_of_default": st.column_config.NumberColumn("Chance of default", format="%.0f%%"),
        "decision": "Decision",
    })
    st.caption("All other answers stay the same. These are model estimates from a small dataset, "
               "so a smaller loan does not always score lower.")


def batch_tab(saved, data):
    st.write("Upload a CSV file with one applicant per row.")
    sample = data[list(applicant)].head(10).to_csv(index=False)
    st.download_button("Download sample file", sample, "applicants.csv", "text/csv")
    upload = st.file_uploader("Applicants file", type="csv")
    if upload is None:
        return
    try:
        result = score_many(pd.read_csv(upload), saved)
    except ValueError as error:
        st.error(str(error))
        return

    high = (result["decision"] == "high risk").sum()
    first, second, third = st.columns(3)
    first.metric("Applicants", len(result))
    second.metric("High risk", int(high))
    third.metric("Low risk", int(len(result) - high))
    result = result.sort_values("chance_of_default", ascending=False)
    front = ["chance_of_default", "decision"]
    st.dataframe(result[front + [c for c in result.columns if c not in front]],
                 hide_index=True, width="stretch")
    st.download_button("Download results", result.to_csv(index=False), "results.csv",
                       "text/csv", type="primary")


def performance_tab():
    metrics = pd.read_csv("results/metrics.csv")
    best = metrics.loc[metrics["cv_roc_auc"].idxmax()]
    st.subheader(f"Selected model: {best['model']}")
    boxes = st.columns(4)
    for box, (title, key) in zip(boxes, [("Precision", "precision"), ("Recall", "recall"),
                                         ("F1-Score", "f1"), ("ROC-AUC", "roc_auc")]):
        box.metric(title, f"{best[key]:.2f}")
    st.caption("Test set, high-risk class, cut-off 0.50.")

    st.markdown("**All models**")
    table = metrics[["model", "precision", "recall", "f1", "roc_auc", "accuracy", "cv_roc_auc"]]
    table.columns = ["Model", "Precision", "Recall", "F1-Score", "ROC-AUC", "Accuracy",
                     "CV ROC-AUC"]
    st.dataframe(table, hide_index=True, width="stretch")

    st.markdown("**Effect of the cut-off**")
    cut = pd.read_csv("results/threshold.csv")
    cut.columns = ["Cut-off", "Precision", "Recall", "F1-Score", "Cost"]
    st.dataframe(cut, hide_index=True, width="stretch")

    left, right = st.columns(2)
    left.image("results/roc_curve.png")
    right.image("results/confusion_matrix.png")

    st.markdown("**Fairness check by age group**")
    groups = pd.read_csv("results/fairness.csv")
    for column in groups.columns[2:]:
        groups[column] *= 100
    percent = st.column_config.NumberColumn
    st.dataframe(groups, hide_index=True, width="stretch", column_config={
        "age_group": "Age group",
        "applicants": "Applicants",
        "actually_bad": percent("Actually defaulted", format="%.0f%%"),
        "flagged_high_risk": percent("Marked high risk", format="%.0f%%"),
        "bad_caught": percent("Defaulters caught", format="%.0f%%"),
        "good_wrongly_flagged": percent("Good wrongly marked", format="%.0f%%"),
    })
    st.caption("Test set with the model's own cut-off. Small groups give rough figures.")


def insights_tab(data):
    data = data.assign(bad=(data["default"] == 2) * 100)
    first, second, third = st.columns(3)
    first.metric("Applicants", f"{len(data):,}")
    second.metric("Defaulted", f"{data['bad'].mean():.0f}%")
    third.metric("Median loan", f"{data['amount'].median():,.0f} DM")

    choice = st.selectbox("Default rate by", ["credit_history", "checking_balance",
                                              "savings_balance", "installment_rate",
                                              "employment_length", "purpose"],
                          format_func=LABELS.get)
    rates = data.groupby(choice)["bad"].mean().sort_values(ascending=False).reset_index()
    bar_chart(rates, "bad", choice, "defaulted (%)")

    st.markdown("**Features that matter most to the model**")
    st.image("results/feature_importance.png", width=750)


st.title("💳 Credit Scoring")
st.write("Estimate an applicant's chance of default from their financial history.")

saved_model = load_model()
applicants = load_applicants()
assess, batch, performance, insights = st.tabs(
    ["Check an applicant", "Check many applicants", "Model performance", "Data insights"])
with assess:
    assess_tab(saved_model, applicants)
with batch:
    batch_tab(saved_model, applicants)
with performance:
    performance_tab()
with insights:
    insights_tab(applicants)

import joblib
import pandas as pd
import streamlit as st

from predict import applicant, score

st.title("Credit Scoring")
st.caption("Student project on the German Credit dataset. Not for real lending decisions.")

data = pd.read_csv("data/credit.csv")
saved = joblib.load("model.joblib")

answers = {}
columns = st.columns(2)
for i, (name, default) in enumerate(applicant.items()):
    box = columns[i % 2]
    label = name.replace("_", " ").capitalize()
    if isinstance(default, str):
        options = sorted(data[name].unique())
        answers[name] = box.selectbox(label, options, index=options.index(default))
    else:
        low, high = int(data[name].min()), int(data[name].max())
        answers[name] = box.number_input(label, low, high, default)

if st.button("Check risk"):
    risk, effects = score(answers, saved)
    st.metric("Chance of default", f"{risk:.0%}")
    if risk >= saved["threshold"]:
        st.error("High risk")
    else:
        st.success("Low risk")
    st.subheader("What moved the score")
    top = pd.Series(effects).sort_values(key=abs, ascending=False).head(6)
    st.bar_chart(top * 100, horizontal=True)
    st.caption("Percentage points compared with a typical applicant.")

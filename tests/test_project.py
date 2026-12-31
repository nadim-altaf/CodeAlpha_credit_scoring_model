import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from features import load_data, load_raw
from predict import applicant, make_report, loan_options, score, score_many
from train import build_pipeline, group_report, total_cost


@pytest.fixture(scope="module")
def saved():
    # a small quick model, enough to test the scoring code
    X, y = load_data()
    model = build_pipeline(LogisticRegression(max_iter=2000), X).fit(X, y)
    typical = {c: X[c].mode()[0] for c in X.columns}
    return {"model": model, "threshold": 0.22, "typical": typical}


def test_labels_are_all_mapped():
    assert not load_raw().isna().any().any()


def test_sensitive_columns_are_not_used():
    X, y = load_data()
    assert "personal_status" not in X
    assert "foreign_worker" not in X
    assert len(X) == 1000 and y.sum() == 300


def test_score_returns_probability(saved):
    risk, effects = score(applicant, saved)
    assert 0 <= risk <= 1
    assert set(effects) == set(applicant)


def test_score_many_adds_decisions(saved):
    result = score_many(load_raw().head(5), saved)
    assert len(result) == 5
    assert set(result["decision"]) <= {"high risk", "low risk"}


@pytest.mark.parametrize("column, value", [("age", "abc"), ("purpose", "boat"), ("amount", -5)])
def test_score_many_rejects_bad_values(saved, column, value):
    table = pd.DataFrame([{**applicant, column: value}])
    with pytest.raises(ValueError, match=column):
        score_many(table, saved)


def test_score_many_rejects_missing_column(saved):
    with pytest.raises(ValueError, match="Missing columns"):
        score_many(pd.DataFrame([applicant]).drop(columns="age"), saved)


def test_loan_options(saved):
    assert len(loan_options(applicant, saved)) == 9


def test_missed_bad_applicant_costs_more():
    y = pd.Series([1, 0])
    assert total_cost(y, pd.Series([0, 0])) == 5
    assert total_cost(y, pd.Series([1, 1])) == 1


def test_report_contains_decision(saved):
    risk, effects = score(applicant, saved)
    text = make_report(applicant, risk, effects, saved["threshold"])
    assert "Decision:" in text and "amount: 3000" in text


def test_group_report():
    age = pd.Series([22, 25, 50, 60])
    y = pd.Series([1, 0, 1, 0])
    report = group_report(age, y, pd.Series([True, True, False, False]))
    assert list(report["applicants"]) == [2, 2]
    assert list(report["bad_caught"]) == [1.0, 0.0]

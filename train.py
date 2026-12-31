import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             brier_score_loss, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict, cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import load_data

SEED = 42
# from the dataset notes: missing a bad applicant costs 5x more than rejecting a good one
COST_MISSED_BAD = 5
COST_REJECTED_GOOD = 1


def build_pipeline(model, X):
    text_cols = X.select_dtypes(exclude="number").columns.tolist()
    num_cols = X.select_dtypes(include="number").columns.tolist()
    prep = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), text_cols),
    ])
    return Pipeline([("prep", prep), ("model", model)])


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    # each model with the settings to search over
    models = {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, class_weight="balanced"),
            {"model__C": [0.01, 0.03, 0.1, 0.3, 1, 3]}),
        "Decision Tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
            {"model__max_depth": [3, 4, 5, 6], "model__min_samples_leaf": [10, 20, 40]}),
        "Random Forest": (
            RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=SEED),
            {"model__min_samples_leaf": [2, 5, 10], "model__max_features": ["sqrt", 0.3]}),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows, fitted = [], {}
    _, ax = plt.subplots(figsize=(6, 5))

    for name, (model, grid) in models.items():
        search = GridSearchCV(build_pipeline(model, X), grid, cv=cv, scoring="roc_auc", n_jobs=-1)
        search.fit(X_train, y_train)
        pipe, cv_auc = search.best_estimator_, search.best_score_
        print(name, search.best_params_)
        repeated = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
        spread = cross_val_score(pipe, X_train, y_train, cv=repeated, scoring="roc_auc", n_jobs=-1)
        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)[:, 1]
        rows.append({
            "model": name,
            "cv_roc_auc": cv_auc,
            "repeated_cv_mean": spread.mean(),
            "repeated_cv_std": spread.std(),
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred),
            "roc_auc": roc_auc_score(y_test, prob),
        })
        fitted[name] = pipe
        RocCurveDisplay.from_predictions(y_test, prob, name=name, ax=ax)

    results = pd.DataFrame(rows).round(3)
    print(results.to_string(index=False))
    results.to_csv("results/metrics.csv", index=False)

    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_title("ROC curves (test set)")
    plt.tight_layout()
    plt.savefig("results/roc_curve.png", dpi=150)

    # pick on cross-validation so the test set stays unseen
    best = results.loc[results["cv_roc_auc"].idxmax(), "model"]
    print(f"\nbest model: {best}")
    # reweighted classes distort probabilities, so calibrate them
    model = CalibratedClassifierCV(fitted[best], method="sigmoid", cv=5)
    model.fit(X_train, y_train)
    threshold = find_threshold(model, X_train, y_train, cv)
    prob = model.predict_proba(X_test)[:, 1]
    raw = fitted[best].predict_proba(X_test)[:, 1]
    print(f"brier score: {brier_score_loss(y_test, raw):.3f} before calibration, "
          f"{brier_score_loss(y_test, prob):.3f} after")
    report = pd.DataFrame([score_at(y_test, prob, t) for t in (0.5, threshold)])
    print(report.to_string(index=False))
    report.to_csv("results/threshold.csv", index=False)

    ConfusionMatrixDisplay.from_predictions(
        y_test, (prob >= threshold).astype(int), display_labels=["good", "bad"], cmap="Blues")
    plt.title(f"{best}, threshold {threshold:.2f}")
    plt.tight_layout()
    plt.savefig("results/confusion_matrix.png", dpi=150)

    plot_importance(model, X_test, y_test)
    group_report(X_test["age"], y_test, prob >= threshold).to_csv(
        "results/fairness.csv", index=False)
    # typical applicant, used to explain individual decisions
    typical = {c: X_train[c].median() if X_train[c].dtype.kind in "if" else X_train[c].mode()[0]
               for c in X_train.columns}
    joblib.dump({"model": model, "threshold": threshold, "typical": typical}, "model.joblib")


def total_cost(y, pred):
    missed = ((y == 1) & (pred == 0)).sum()
    rejected = ((y == 0) & (pred == 1)).sum()
    return int(missed * COST_MISSED_BAD + rejected * COST_REJECTED_GOOD)


def find_threshold(model, X, y, cv):
    # uses out-of-fold predictions on the training data only
    prob = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
    options = [t / 100 for t in range(10, 91)]
    return min(options, key=lambda t: total_cost(y, (prob >= t).astype(int)))


def score_at(y, prob, threshold):
    pred = (prob >= threshold).astype(int)
    return {
        "threshold": threshold,
        "precision": round(precision_score(y, pred), 3),
        "recall": round(recall_score(y, pred), 3),
        "f1": round(f1_score(y, pred), 3),
        "cost": total_cost(y, pred),
    }


def group_report(age, y, flagged):
    """Compare how the model treats different age groups."""
    frame = pd.DataFrame({
        "group": pd.cut(age, [0, 29, 45, 200], labels=["under 30", "30 to 45", "over 45"]),
        "bad": y.astype(bool),
        "flagged": flagged,
    })
    rows = []
    for name, part in frame.groupby("group", observed=True):
        rows.append({
            "age_group": name,
            "applicants": len(part),
            "actually_bad": round(part["bad"].mean(), 3),
            "flagged_high_risk": round(part["flagged"].mean(), 3),
            "bad_caught": round(part.loc[part["bad"], "flagged"].mean(), 3),
            "good_wrongly_flagged": round(part.loc[~part["bad"], "flagged"].mean(), 3),
        })
    return pd.DataFrame(rows)


def plot_importance(model, X, y):
    imp = permutation_importance(
        model, X, y, scoring="roc_auc", n_repeats=20, random_state=SEED, n_jobs=-1)
    top = pd.Series(imp.importances_mean, index=X.columns).nlargest(10).sort_values()
    plt.figure(figsize=(7, 5))
    top.plot.barh()
    plt.xlabel("drop in ROC-AUC when shuffled")
    plt.title("Top 10 features")
    plt.tight_layout()
    plt.savefig("results/feature_importance.png", dpi=150)


if __name__ == "__main__":
    main()

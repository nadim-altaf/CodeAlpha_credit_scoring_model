import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import load_data

SEED = 42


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

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=20, class_weight="balanced", random_state=SEED),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced", random_state=SEED),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows, fitted = [], {}
    _, ax = plt.subplots(figsize=(6, 5))

    for name, model in models.items():
        pipe = build_pipeline(model, X)
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc").mean()
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)[:, 1]
        rows.append({
            "model": name,
            "cv_roc_auc": cv_auc,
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
    ConfusionMatrixDisplay.from_estimator(
        fitted[best], X_test, y_test, display_labels=["good", "bad"], cmap="Blues")
    plt.title(best)
    plt.tight_layout()
    plt.savefig("results/confusion_matrix.png", dpi=150)
    joblib.dump(fitted[best], "model.joblib")


if __name__ == "__main__":
    main()

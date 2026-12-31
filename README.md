# Credit Scoring Model

[![tests](https://github.com/nadim-altaf/CodeAlpha_credit_scoring_model/actions/workflows/tests.yml/badge.svg)](https://github.com/nadim-altaf/CodeAlpha_credit_scoring_model/actions/workflows/tests.yml)

Estimates how likely a loan applicant is to default, using their financial history, and explains
the result. Built as Task 1 of the CodeAlpha internship.

![A scored applicant with the factors behind the result](docs/app.png)

## Highlights

- **Three models compared:** Logistic Regression, Decision Tree and Random Forest.
- **Test results:** ROC-AUC 0.80. At the chosen cut-off, recall is 0.83 and precision is 0.47.
- **Explained decisions:** each result shows which answers raised or lowered the risk.
- **Web app:** score one applicant or a whole CSV file, compare loan terms and download a report.
- **Checked for fairness:** results are compared across age groups.

## Quick start

Needs Python 3.10 or newer.

```
git clone https://github.com/nadim-altaf/CodeAlpha_credit_scoring_model.git
cd CodeAlpha_credit_scoring_model
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate` on Windows, or
`source .venv/bin/activate` on macOS and Linux. Then run:

```
pip install -r requirements.txt
python train.py
streamlit run app.py
```

Training takes about a minute. To score the example applicant in the terminal, run
`python predict.py`, or `python predict.py applicant.json` with your own JSON file using the
same fields.

## The app

| Tab | What it does |
|---|---|
| Check an applicant | Chance of default, decision, reasons, other loan terms, report download |
| Check many applicants | Scores a CSV file and downloads the decisions |
| Model performance | Metrics, ROC curves, confusion matrix and fairness table |
| Data insights | Default rates and the most important features |

![Applicant form](docs/form.png)

## How it works

```mermaid
flowchart LR
    A[Raw data] --> B[Correct labels]
    B --> C[Build features]
    C --> D[Tune 3 models]
    D --> E[Calibrate best]
    E --> F[Choose cut-off]
    F --> G[App]
```

## Dataset

German Credit data (Statlog, UCI Machine Learning Repository, CC BY 4.0): 1000 applicants,
700 good and 300 bad. The CSV comes from
[this mirror](https://github.com/stedy/Machine-Learning-with-R-datasets).

The commonly shared copy has wrong descriptions for several fields, including credit history,
savings and checking account. `labels.py` corrects them using
[Groemping (2019)](https://www1.beuth-hochschule.de/FB_II/reports/Report-2019-004.pdf).

Financial history used: payment history, existing credits and other instalment plans (debts),
savings and checking account, and the instalment as a share of disposable income. The data has
no raw income figure.

## Features

- `monthly_payment`: loan amount / duration
- `debt_burden`: instalment share of income (level 1 to 4) x number of credits
- `past_payment_problem`: past delays or a critical account
- `low_savings`: no savings account or below 100 DM
- `overdrawn`: negative checking balance
- `other_debt_plan`: instalment plans with a bank or store
- `stable_job`: 4 years or more in the current job

Sex, marital status and foreign worker status are not used by the model. Age is kept.

## Method

- 80/20 stratified split.
- Each model is tuned with 5-fold grid search on the training set, scored by ROC-AUC.
- The model with the best cross-validation score is chosen.
- Its probabilities are calibrated, so a 40% risk means roughly 4 in 10 similar applicants default.
- The decision threshold is set on out-of-fold training predictions to minimise cost. A missed
  bad applicant costs 5 and a rejected good one costs 1, as given in the dataset notes.

## Results

Test set of 200 applicants. Precision, recall and F1 are for the "bad" class, at threshold 0.5.

| Model | CV ROC-AUC | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.776 | 0.735 | 0.541 | 0.767 | 0.634 | 0.795 |
| Decision Tree | 0.734 | 0.610 | 0.418 | 0.767 | 0.541 | 0.725 |
| Random Forest | 0.794 | 0.765 | 0.597 | 0.667 | 0.630 | 0.802 |

Repeated cross-validation on the training set (5 folds, 5 repeats), ROC-AUC:

| Model | Mean | Std |
|---|---|---|
| Logistic Regression | 0.773 | 0.043 |
| Decision Tree | 0.728 | 0.037 |
| Random Forest | 0.789 | 0.034 |

Random Forest scores highest in cross-validation. On the test set it is close to Logistic
Regression.

Effect of the threshold on the calibrated Random Forest:

| Threshold | Precision | Recall | F1 | Cost |
|---|---|---|---|---|
| 0.50 | 0.714 | 0.500 | 0.588 | 162 |
| 0.22 | 0.467 | 0.833 | 0.599 | 107 |

The lower threshold catches many more bad applicants and lowers the cost, but it also rejects
more good ones.

![ROC curves](results/roc_curve.png)

![Confusion matrix](results/confusion_matrix.png)

![Feature importance](results/feature_importance.png)

## Fairness

Random Forest at its own cut-off, on the test set:

| Age | Applicants | Actually defaulted | Marked high risk | Defaulters caught | Good wrongly marked |
|---|---|---|---|---|---|
| under 30 | 79 | 43% | 63% | 79% | 51% |
| 30 to 45 | 76 | 24% | 46% | 94% | 31% |
| over 45 | 45 | 18% | 49% | 75% | 43% |

Good applicants under 30 are marked high risk more often than those aged 30 to 45. Age is a model
input, and this gap would need to be addressed before any real use. The groups are small, so the
figures are rough.

### Would removing age help?

`python age_check.py` compares the model with and without age, averaged over five splits of all
1000 applicants. These figures use a different method from the table above.

| | With age | Without age |
|---|---|---|
| ROC-AUC | 0.799 | 0.796 |
| Cost | 519 | 537 |
| Good wrongly marked, under 30 | 69% | 65% |
| Good wrongly marked, 30 to 45 | 50% | 57% |
| Good wrongly marked, over 45 | 47% | 51% |

Without age the gap is smaller, but mostly because older good applicants are marked more often.
Age is still in the model, and the gap is an open issue.

## Project structure

| File | Purpose |
|---|---|
| `labels.py` | Corrects the dataset's descriptions |
| `features.py` | Loads the data and builds features |
| `train.py` | Tunes, compares and saves the model, and writes `results/` |
| `predict.py` | Scores applicants and explains results |
| `app.py` | Streamlit web app |
| `age_check.py` | Compares the model with and without age |
| `tests/` | Automated tests |

## Tests

```
pip install pytest
python -m pytest
```

GitHub Actions runs these on every push.

## Built with

Python, pandas, scikit-learn, Matplotlib and Streamlit.

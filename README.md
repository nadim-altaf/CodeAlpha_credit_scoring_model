# Credit Scoring Model

Predicts whether a loan applicant is a good or bad credit risk from their financial history.
Built as Task 1 of the CodeAlpha internship.

## Dataset

German Credit data (Statlog, UCI Machine Learning Repository, CC BY 4.0): 1000 applicants,
700 good and 300 bad. The CSV comes from
[this mirror](https://github.com/stedy/Machine-Learning-with-R-datasets).
It has no income column, so `installment_rate` (payment as a share of disposable income)
is used instead.

## Features

- `monthly_payment`: loan amount / duration
- `amount_per_dependent`: loan amount / dependents
- `debt_burden`: installment rate x number of existing credits
- `bad_history`: delayed or critical credit history
- `no_savings`: low or unknown savings
- `overdrawn`: negative checking balance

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
| Logistic Regression | 0.773 | 0.750 | 0.558 | 0.800 | 0.658 | 0.801 |
| Decision Tree | 0.715 | 0.625 | 0.429 | 0.750 | 0.545 | 0.734 |
| Random Forest | 0.796 | 0.775 | 0.615 | 0.667 | 0.640 | 0.800 |

Repeated cross-validation on the training set (5 folds, 5 repeats), ROC-AUC:

| Model | Mean | Std |
|---|---|---|
| Logistic Regression | 0.774 | 0.041 |
| Decision Tree | 0.719 | 0.043 |
| Random Forest | 0.795 | 0.032 |

Random Forest scores highest in cross-validation. On the test set it is about level with
Logistic Regression.

Calibration lowers the Brier score (smaller is better) from 0.172 to 0.157.

Effect of the threshold on the calibrated Random Forest:

| Threshold | Precision | Recall | F1 | Cost |
|---|---|---|---|---|
| 0.50 | 0.681 | 0.533 | 0.598 | 155 |
| 0.18 | 0.409 | 0.867 | 0.556 | 115 |

The lower threshold catches many more bad applicants and lowers the cost, but it also rejects
more good ones.

![ROC curves](results/roc_curve.png)

![Confusion matrix](results/confusion_matrix.png)

![Feature importance](results/feature_importance.png)

## Run

```
pip install -r requirements.txt
python train.py
python predict.py
streamlit run app.py
```

`predict.py` prints the risk and the main factors behind it. It also accepts a JSON file with
the same fields as the example applicant: `python predict.py applicant.json`.

## Limitations

The data is small and old, so this is a learning project and not fit for real lending decisions.
The factors shown change one answer at a time, so they do not add up to the total risk.

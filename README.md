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

## Results

Test set of 200 applicants. Precision, recall and F1 are for the "bad" class.

| Model | CV ROC-AUC | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.761 | 0.745 | 0.552 | 0.800 | 0.653 | 0.807 |
| Decision Tree | 0.689 | 0.640 | 0.440 | 0.733 | 0.550 | 0.689 |
| Random Forest | 0.794 | 0.755 | 0.571 | 0.733 | 0.642 | 0.807 |

Random Forest is chosen because it has the best cross-validation score.
On the test set it is about level with Logistic Regression.

![ROC curves](results/roc_curve.png)

![Confusion matrix](results/confusion_matrix.png)

## Run

```
pip install -r requirements.txt
python train.py
python predict.py
```

## Limitations

The data is small and old, so this is a learning project and not fit for real lending decisions.
The risk score is not a calibrated probability, because the classes are reweighted.

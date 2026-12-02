# Credit Risk Prediction with Explainable Decisions

Predicting whether a loan applicant will have repayment difficulties,
and explaining each decision, using the Home Credit Default Risk dataset.

## Problem

**Goal:** for each loan application, predict the probability that the client
will have payment difficulties (`TARGET = 1`) or repay normally (`TARGET = 0`).

**Unit of prediction:** one loan application (`SK_ID_CURR`). Data from the other
tables (previous loans, credit bureau history, installments) is aggregated
to one row per application.

## Evaluation

- **Main metric: ROC-AUC.** It measures how well the model ranks risky
  applicants above safe ones, and is the competition's official metric.
- **Why not accuracy:** only about 8% of applicants default, so a model
  predicting "no default" for everyone would reach about 92% accuracy
  while being useless.

## Business trade-off

The model outputs a probability, and the lender chooses a cut-off:
- Approving a client who defaults causes a direct financial loss.
- Refusing a client who would have repaid loses a customer and revenue.

The decision threshold is chosen based on the relative cost of these two errors.

## Constraints

- **Explainability:** every refusal must come with its main reasons.
- **Fairness:** the model is checked for unequal treatment across groups
  such as age and gender.

## Targets

| Model | Expected ROC-AUC |
|---|---|
| Logistic regression (baseline) | ~0.74 |
| LightGBM with engineered features | ~0.78+ |
| Best Kaggle scores (reference) | ~0.80 |
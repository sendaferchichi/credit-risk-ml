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

## Results

| Model | AUC (validation) |
|---|---|
| Dummy (no information) | 0.500 |
| Logistic regression (baseline) | 0.752 |
| LightGBM (first version) | 0.770 |
| LightGBM (tuned, 5-fold CV) | 0.777 ± 0.003 |

## What drives the predictions

![Feature importance](reports/shap_bar.png)
![SHAP beeswarm](reports/shap_beeswarm.png)

The three external scores (`EXT_SOURCE_1/2/3`) dominate. Features I engineered from
the history tables (`CREDIT_TERM`, `INST_LATE_SHARE`, `BUREAU_TOTAL_DEBT`) are among
the most important.

## Final model and decision

Final model: LightGBM, trained **without gender and age** (see Fairness).
Validation AUC: **0.775** (the 5-fold CV figure above was measured before
removing those two columns). Without the external scores, AUC falls to 0.750.

The lender's cost ratio (a default costs 5.67x a refused good client) gives a
refusal threshold of 1/(5.67+1) = 0.15. At that threshold, on validation data:
- 14.0% of applicants refused
- 44.8% of defaulters caught
- 11.3% of good clients wrongly refused

## Fairness

- **Gender:** at threshold 0.15, women were refused 11.0% of the time, men 20.0%.
  Removing gender reduced the gap by about 25% at a cost of 0.0019 AUC.
- **Age:** refusal rates were 25.4% (<30), 16.4% (30-45), 9.6% (45-60), 3.9% (60+).
  Removing age cost 0.0014 AUC but did **not** reduce the gap (under-30s: 27.9%),
  because age is encoded in other features (employment length, loan history).
  Excluding it is a procedural safeguard, not a fix.
- Groups were checked one attribute at a time; the final model excludes both.

## Demo

![Demo](reports/demo.png)

A Streamlit page shows the decision, the default probability and the top
SHAP reasons for example clients. A FastAPI endpoint (`/predict`) serves the same.

## Limitations

- 55% of defaulters are still approved at this threshold.
- The strongest reasons are third-party scores (`EXT_SOURCE_*`), which are opaque.
- Evaluated on a single random validation split, not a time-based split.
- The API expects the 109 prepared features; missing values give unreliable answers.

## How to run

    python -m pip install -r requirements.txt
    python -m src.train
    python -m pytest tests
    python -m uvicorn src.api:app
    python -m streamlit run app.py

The Kaggle data goes in `data/`, and notebooks 01-06 build `train_prepared.pkl`.

## Run with Docker

    python -m src.train        # creates models/model.pkl and models/schema.pkl
    docker build -t credit-risk-api .
    docker run --rm -p 8000:8000 credit-risk-api

Then open http://127.0.0.1:8000/docs. The image contains the trained model,
so it must be built after training.
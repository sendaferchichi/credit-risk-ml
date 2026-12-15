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

Measured on the **final model** (gender and age excluded), threshold 0.15, validation set:

| Group | Refused | Good clients wrongly refused | Defaulters caught |
|---|---|---|---|
| Women | 11.7% | 9.6% | 40.2% |
| Men | 18.4% | 14.8% | 50.8% |
| Under 30 | 27.9% | 23.7% | 61.5% |
| 30-45 | 15.5% | 12.4% | 47.4% |
| 45-60 | 9.7% | 7.8% | 35.2% |
| 60+ | 4.0% | 3.2% | 19.4% |

- Excluding gender narrowed the gender gap from 9.0 to 6.7 points, at a cost of 0.0019 AUC.
- Excluding age cost 0.0015 AUC and did **not** shrink the age gap, because age is
  encoded in other features (employment length, loan history). It is a procedural
  safeguard, not a fix.
- Young clients who would have repaid are wrongly refused about 7 times more often
  than clients over 60. I did not mitigate this; options are fairness-constrained
  training or a different decision policy, each with trade-offs for the business.
  
  - **Is the gender gap the model or the data?** Real default rates are 7.0% (women) and
  10.2% (men); the model's average predicted risk is 7.3% and 9.4%, so it is roughly
  calibrated by gender and the refusal gap largely mirrors a real gap. Because base
  rates differ, calibration and equal error rates cannot both hold, so the choice of
  fairness criterion is a business decision.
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
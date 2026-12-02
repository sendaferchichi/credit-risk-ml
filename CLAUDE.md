# Project context: Credit Risk ML

## About me
- Computer science student, preparing to apply for AI/ML jobs.
- I understand ML concepts but this is my first end-to-end ML project.
- Did a summer internship at Linedata (fintech) on configuration automation,
  so I'm comfortable with engineering; I want to lean on that (pipelines,
  config files, deployment).

## How I want to work
- This is a learning project: guide me step by step, don't build everything for me.
- Explain the idea in plain language before showing code.
- Keep feedback short and iterative; one step at a time.
- Ask me to interpret outputs and make choices myself, then give feedback.
- When I explain something, push me to give the reason, the consequence,
  and what I do about it (interview-style answers).
- Point out when my explanations or examples are inconsistent.

## The project
Predict whether a loan applicant will have payment difficulties, and explain
each decision. Dataset: Kaggle "Home Credit Default Risk".
- Target: `TARGET` (1 = payment difficulties, 0 = repaid). About 8% positives.
- One row = one application (`SK_ID_CURR`). Other tables get aggregated to
  one row per application.
- Main metric: ROC-AUC (not accuracy, because of the class imbalance).
- Constraints: explainability (reasons for each refusal, SHAP) and fairness
  checks (age, gender).
- Targets: logistic regression baseline ~0.74 AUC, LightGBM ~0.78+.

## Plan (phases)
1. Frame the problem: done (in README.md)
2. Explore the data: IN PROGRESS
3. Prepare data and features (join tables, e.g. credit/income ratio)
4. Baseline: logistic regression
5. Main model: LightGBM + tuning (optuna)
6. Evaluate and choose the approve/refuse threshold (business trade-off)
7. Explainability (SHAP) and fairness (fairlearn)
8. Make it a real system: src/ code, YAML config, MLflow, pytest
9. Deploy: FastAPI + Streamlit demo + Docker
10. README and portfolio story

## Current status
- Phase 2, step 1: loaded application_train.csv in
  notebooks/01_exploration.ipynb and looked at head().
- Next: check shape and TARGET distribution, pick 3 interesting columns
  (using HomeCredit_columns_description.csv), then look at missing values.

## Environment (Windows 11)
- Laptop: i7-12650H, 16 GB RAM, RTX 3050 6 GB.
- Project folder: C:\Projects\credit-risk-ml
- Virtual env: .venv with Python 3.12.10. The global Python is 3.15, which is
  too new for some libraries; never install into it.
- Windows Smart App Control blocks .exe files inside .venv: always use
  `python -m pip ...`, `python -m pytest`, etc.
- Shell: PowerShell. Activate with `.venv\Scripts\activate`.
- Installed: pandas, numpy, matplotlib, seaborn, jupyter, scikit-learn,
  lightgbm, shap.
- Folders: data/ (Kaggle CSVs, gitignored), notebooks/, src/, models/, reports/.
- .gitignore: .venv/, data/, models/, __pycache__/, .ipynb_checkpoints/
import joblib
import numpy as np
import pandas as pd
import shap

from src.data import load_config, load_data, split_data


def top_reasons(model, X_row, n=5):
    """Return the n features that push this client's score the most."""
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_row)
    if isinstance(sv, list):      # some SHAP versions return one array per class
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    contrib = pd.Series(sv[0], index=X_row.columns)
    order = contrib.abs().sort_values(ascending=False).index
    return contrib[order][:n]


if __name__ == "__main__":
    config = load_config()
    df, X, y = load_data(config)
    X_train, X_valid, y_train, y_valid = split_data(X, y, config)
    model = joblib.load("models/model.pkl")

    p = model.predict_proba(X_valid)[:, 1]
    i = int(p.argmax())                      # the riskiest client in validation
    row = X_valid.iloc[[i]]
    print(f"Default probability: {p[i]:.1%}")
    print(top_reasons(model, row))
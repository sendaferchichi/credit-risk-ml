import joblib
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

from src.data import load_config, load_data, split_data


def main():
    config = load_config()
    df, X, y = load_data(config)
    X_train, X_valid, y_train, y_valid = split_data(X, y, config)

    model = lgb.LGBMClassifier(**config["model"], random_state=42, verbose=-1)
    model.fit(X_train, y_train)

    auc = roc_auc_score(y_valid, model.predict_proba(X_valid)[:, 1])
    print(f"Validation AUC: {auc:.4f}")

    joblib.dump(model, "models/model.pkl")
    print("Model saved to models/model.pkl")


if __name__ == "__main__":
    main()
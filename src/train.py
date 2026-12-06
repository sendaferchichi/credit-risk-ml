import joblib
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

from src.data import load_config, load_data, split_data
from src.decision import decide, threshold_from_ratio


def main():
    config = load_config()
    df, X, y = load_data(config)
    X_train, X_valid, y_train, y_valid = split_data(X, y, config)

    model = lgb.LGBMClassifier(**config["model"], random_state=42, verbose=-1)
    model.fit(X_train, y_train)

    p_valid = model.predict_proba(X_valid)[:, 1]
    print(f"Validation AUC: {roc_auc_score(y_valid, p_valid):.4f}")

    ratio = config["decision"]["cost_ratio"]
    refuse = decide(p_valid, ratio)
    is_defaulter = (y_valid == 1).values

    print(f"Threshold: {threshold_from_ratio(ratio):.3f}")
    print(f"Clients refused: {refuse.mean():.1%}")
    print(f"Defaulters caught: {refuse[is_defaulter].mean():.1%}")
    print(f"Good clients wrongly refused: {refuse[~is_defaulter].mean():.1%}")

    joblib.dump(model, "models/model.pkl")
    print("Model saved to models/model.pkl")


if __name__ == "__main__":
    main()
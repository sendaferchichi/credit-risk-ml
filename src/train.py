import joblib
import lightgbm as lgb
import mlflow
from sklearn.metrics import roc_auc_score

from src.data import load_config, load_data, split_data
from src.decision import decide, threshold_from_ratio


def main():
    config = load_config()
    df, X, y = load_data(config)
    X_train, X_valid, y_train, y_valid = split_data(X, y, config)
    ratio = config["decision"]["cost_ratio"]

    with mlflow.start_run():
        model = lgb.LGBMClassifier(**config["model"], random_state=42, verbose=-1)
        model.fit(X_train, y_train)

        p_valid = model.predict_proba(X_valid)[:, 1]
        auc = roc_auc_score(y_valid, p_valid)
        refuse = decide(p_valid, ratio)
        is_defaulter = (y_valid == 1).values

        metrics = {
            "auc": auc,
            "refused_share": float(refuse.mean()),
            "defaulters_caught": float(refuse[is_defaulter].mean()),
            "good_wrongly_refused": float(refuse[~is_defaulter].mean()),
        }

        mlflow.log_params(config["model"])
        mlflow.log_param("excluded_columns", config["excluded_columns"])
        mlflow.log_param("cost_ratio", ratio)
        mlflow.log_metrics(metrics)

        print(f"Validation AUC: {auc:.4f}")
        print(f"Threshold: {threshold_from_ratio(ratio):.3f}")
        print(f"Clients refused: {metrics['refused_share']:.1%}")
        print(f"Defaulters caught: {metrics['defaulters_caught']:.1%}")
        print(f"Good clients wrongly refused: {metrics['good_wrongly_refused']:.1%}")

        joblib.dump(model, "models/model.pkl")
        print("Model saved to models/model.pkl")
        
        schema = {
            "columns": list(X_train.columns),
            "categories": {
                c: list(X_train[c].cat.categories)
                for c in X_train.columns
                if str(X_train[c].dtype) == "category"
            },
        }
        joblib.dump(schema, "models/schema.pkl")
        print(f"Schema saved: {len(schema['columns'])} columns, "
              f"{len(schema['categories'])} categorical")

if __name__ == "__main__":
    main()
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from src.data import load_config
from src.decision import decide, threshold_from_ratio
from src.explain import top_reasons

app = FastAPI(title="Credit risk API")

config = load_config()
model = joblib.load("models/model.pkl")
schema = joblib.load("models/schema.pkl")


class Client(BaseModel):
    features: dict


def to_frame(features):
    """Turn a dict of feature values into the one-row table the model expects."""
    row = pd.DataFrame([features]).reindex(columns=schema["columns"])
    for col, cats in schema["categories"].items():
        row[col] = pd.Categorical(row[col], categories=cats)
    numeric = [c for c in schema["columns"] if c not in schema["categories"]]
    row[numeric] = row[numeric].astype(float)
    return row


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(client: Client):
    row = to_frame(client.features)
    p = float(model.predict_proba(row)[:, 1][0])
    ratio = config["decision"]["cost_ratio"]
    reasons = top_reasons(model, row)
    return {
        "default_probability": p,
        "threshold": threshold_from_ratio(ratio),
        "decision": "refuse" if bool(decide(p, ratio)) else "approve",
        "top_reasons": {name: float(v) for name, v in reasons.items()},
        "features_provided": int(row.notna().sum(axis=1).iloc[0]),
        "features_expected": len(schema["columns"]),
    }
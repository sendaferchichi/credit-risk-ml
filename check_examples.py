import joblib

from src.data import load_config
from src.decision import decide

config = load_config()
model = joblib.load("models/model.pkl")
data = joblib.load("data/examples.pkl")
X, outcome = data["X"], data["outcome"]

p = model.predict_proba(X)[:, 1]
refuse = decide(p, config["decision"]["cost_ratio"])
for i in range(len(X)):
    print(f"Client {i + 1}: {p[i]:.1%} -> {'REFUSE' if refuse[i] else 'approve'} | "
          f"{'defaulted' if outcome.iloc[i] == 1 else 'repaid'}")
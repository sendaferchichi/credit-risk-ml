import joblib
import pandas as pd

from src.data import load_config, load_data, split_data

config = load_config()
df, X, y = load_data(config)
X_train, X_valid, y_train, y_valid = split_data(X, y, config)

bad = X_valid[y_valid == 1].sample(4, random_state=1)
good = X_valid[y_valid == 0].sample(6, random_state=1)
examples = pd.concat([bad, good]).sample(frac=1, random_state=2)

joblib.dump({"X": examples, "outcome": y_valid.loc[examples.index]}, "data/examples.pkl")
print("Saved", len(examples), "example clients")
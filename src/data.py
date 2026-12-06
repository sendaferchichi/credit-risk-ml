import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

def load_config(path="config.yaml"):
    """Read config.yaml and return it as a Python dictionary."""
    with open(path) as f:
        return yaml.safe_load(f)


def load_data(config):
    """Load the prepared table, return (full table, X, y)."""
    df = pd.read_pickle(config["data"]["prepared_path"])
    target = config["data"]["target"]
    to_drop = [target, config["data"]["id_column"]] + config["excluded_columns"]
    y = df[target]
    X = df.drop(columns=to_drop)
    return df, X, y

def split_data(X, y, config):
    """Split into train and validation using the settings in the config."""
    s = config["split"]
    return train_test_split(
        X, y,
        test_size=s["test_size"],
        stratify=y,
        random_state=s["random_state"],
    )
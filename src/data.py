import pandas as pd
import yaml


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
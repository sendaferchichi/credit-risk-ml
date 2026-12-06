from src.data import load_config, load_data, split_data


def test_excluded_columns_are_not_in_X():
    config = load_config()
    df, X, y = load_data(config)
    for col in config["excluded_columns"]:
        assert col not in X.columns


def test_target_and_id_are_not_in_X():
    config = load_config()
    df, X, y = load_data(config)
    assert config["data"]["target"] not in X.columns
    assert config["data"]["id_column"] not in X.columns


def test_split_keeps_default_rate():
    config = load_config()
    df, X, y = load_data(config)
    X_train, X_valid, y_train, y_valid = split_data(X, y, config)
    assert abs(y_train.mean() - y_valid.mean()) < 0.001
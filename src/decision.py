def threshold_from_ratio(cost_ratio):
    """Refuse a client if their default probability is above this value."""
    return 1 / (cost_ratio + 1)


def decide(probabilities, cost_ratio):
    """Return True where the client should be refused."""
    return probabilities > threshold_from_ratio(cost_ratio)
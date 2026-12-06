import numpy as np

from src.decision import decide, threshold_from_ratio


def test_threshold_from_ratio():
    assert abs(threshold_from_ratio(5) - 1 / 6) < 1e-9


def test_higher_default_cost_means_lower_threshold():
    assert threshold_from_ratio(10) < threshold_from_ratio(2)


def test_decide_refuses_only_above_threshold():
    probs = np.array([0.05, 0.50])
    assert list(decide(probs, 5)) == [False, True]
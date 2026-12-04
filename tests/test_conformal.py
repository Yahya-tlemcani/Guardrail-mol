import numpy as np

from guardrail_mol.judge.conformal import calibrate, radius


def test_exchangeable_coverage():
    rng = np.random.default_rng(63)
    std = rng.uniform(0.1, 2, 60000)
    y = rng.normal(size=len(std)) * std
    q = calibrate(y[:10000], np.zeros(10000), std[:10000], 0.1)
    assert (np.abs(y[10000:]) <= radius(std[10000:], q)).mean() >= 0.89

"""Oracle-independent policy reward calculations."""

import numpy as np

from guardrail_mol.judge.conformal import radius


def reward(
    mean: np.ndarray,
    std: np.ndarray,
    similarity: np.ndarray,
    regime: str,
    beta: float,
    q: float,
    width: float,
    threshold: float,
    floor: float,
) -> np.ndarray:
    """Score cached judge predictions and apply the configured trust region."""
    if regime == "R0":
        score = mean
    elif regime == "R1":
        score = mean - beta * std
    elif regime in {"R2", "R3"}:
        spread = radius(std, q)
        score = np.where((2 * spread <= width) & (similarity >= threshold), mean - spread, floor)
    else:
        raise ValueError(regime)
    return np.where(np.isfinite(score), score, floor)

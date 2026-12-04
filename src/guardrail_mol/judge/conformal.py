"""Normalized split-conformal regression."""

import math

import numpy as np

EPS = 1e-6


def calibrate(y: np.ndarray, mean: np.ndarray, std: np.ndarray, alpha: float) -> float:
    """Compute the finite-sample conformal order statistic."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    scores = np.abs(y - mean) / (std + EPS)
    scores = scores[np.isfinite(scores)]
    rank = math.ceil((len(scores) + 1) * (1 - alpha))
    return float("inf") if rank > len(scores) else float(np.partition(scores, rank - 1)[rank - 1])


def radius(std: np.ndarray, quantile: float) -> np.ndarray:
    """Use the same stabilized scale for prediction and calibration."""
    return quantile * (std + EPS)

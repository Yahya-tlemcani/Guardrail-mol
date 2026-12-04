"""Evaluation on matched molecules, isolated from policy rewards."""

import numpy as np

from guardrail_mol.judge.conformal import radius
from guardrail_mol.judge.ood import diversity


def summarize(
    smiles: list[str],
    mean: np.ndarray,
    std: np.ndarray,
    truth: np.ndarray,
    q: float,
    seen: set[str],
    unique: bool = False,
) -> dict:
    """Return validity and descriptor metrics for matched valid samples."""
    valid = [i for i, s in enumerate(smiles) if s and np.isfinite(truth[i] + mean[i])]
    representatives = list({smiles[i]: i for i in valid}.values())
    indices = representatives if unique else valid
    chosen = [smiles[i] for i in indices]
    errors = np.abs(mean[indices] - truth[indices])
    widths = radius(std[indices], q)
    avg = lambda x: float(np.mean(x)) if len(x) else float("nan")  # noqa: E731
    return dict(
        judge=avg(mean[indices]),
        oracle=avg(truth[indices]),
        gap=avg(mean[indices] - truth[indices]),
        ensemble_std=avg(std[indices]),
        coverage=avg(errors <= widths),
        validity=len(valid) / len(smiles),
        uniqueness=len(representatives) / len(valid) if valid else 0.0,
        novelty=avg([s not in seen for s in chosen]),
        diversity=diversity(chosen),
    )

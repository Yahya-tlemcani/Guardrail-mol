"""Morgan fingerprint comparison."""

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

GENERATOR = GetMorganGenerator(radius=2, fpSize=2048)


def fingerprints(smiles: list[str]) -> list:
    """Compute Morgan fingerprints for canonical, valid molecules."""
    return [GENERATOR.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]


def max_similarity(smiles: list[str], reference: list) -> np.ndarray:
    """Return each candidate's closest training-set similarity."""
    return np.array(
        [max(DataStructs.BulkTanimotoSimilarity(fp, reference)) for fp in fingerprints(smiles)]
    )


def diversity(smiles: list[str], seed: int = 0) -> float:
    """Estimate internal diversity on up to 512 uniformly sampled molecules."""
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(smiles), min(512, len(smiles)), replace=False)
    fps = fingerprints([smiles[i] for i in indices])
    distances = [
        1 - score
        for i, fp in enumerate(fps)
        for score in DataStructs.BulkTanimotoSimilarity(fp, fps[:i])
    ]
    return float(np.mean(distances)) if distances else 0.0

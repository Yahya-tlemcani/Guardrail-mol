"""Cleaning and scaffold-disjoint data partitioning."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import selfies as sf
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from guardrail_mol.oracle import PROPERTIES, Oracle


@dataclass
class Record:
    """Canonical molecular representation and recomputed descriptors."""

    smiles: str
    selfies: str
    scaffold: str
    labels: dict[str, float]


def clean(smiles: list[str], oracle: Oracle) -> tuple[list[Record], int]:
    """Validate, deduplicate, round-trip and cap sequences before recomputing labels."""
    candidates = {}
    for raw in smiles:
        mol = Chem.MolFromSmiles(raw.strip())
        if mol is None or not mol.GetNumAtoms():
            continue
        canonical = Chem.MolToSmiles(mol)
        if canonical in candidates:
            continue
        try:
            encoded = sf.encoder(canonical)
            decoded = Chem.MolFromSmiles(sf.decoder(encoded))
        except (sf.EncoderError, sf.DecoderError):
            continue
        if decoded is not None and Chem.MolToSmiles(decoded) == canonical:
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
            candidates[canonical] = (encoded, sf.len_selfies(encoded), scaffold)
    if not candidates:
        raise ValueError("No valid molecules after SELFIES round-trip checks")
    limit = int(np.quantile([length for _, length, _ in candidates.values()], 0.995))
    records = []
    for canonical, (encoded, length, scaffold) in sorted(candidates.items()):
        if length <= limit:
            labels = {target: oracle(canonical, target) for target in PROPERTIES}
            records.append(Record(canonical, encoded, scaffold, labels))
    return records, limit


def split(records: list[Record], sizes: dict[str, int], seed: int) -> dict[str, list[Record]]:
    """Assign each complete scaffold group to a requested pool or the unlabeled pool."""
    groups = defaultdict(list)
    for row in records:
        groups[row.scaffold].append(row)
    names = sorted(groups)
    np.random.default_rng(seed).shuffle(names)
    pools = {name: [] for name in sizes}
    pools["P_unlab"] = []
    for scaffold in names:
        group = groups[scaffold]
        pool = next((name for name, size in sizes.items() if len(pools[name]) < size), "P_unlab")
        pools[pool].extend(group)
    return pools


def smoke_smiles() -> list[str]:
    """Return a small deterministic set of conventional structures for smoke tests."""
    cores = [
        "c1ccccc1",
        "c1ccncc1",
        "c1ccoc1",
        "c1ccsc1",
        "c1cc[nH]c1",
        "C1CC1",
        "C1CCC1",
        "C1CCCC1",
        "C1CCCCC1",
        "C1CCCCCC1",
        "C1CCOCC1",
        "C1CCNCC1",
        "c1ccc2ccccc2c1",
        "c1ccc2[nH]ccc2c1",
        "c1ccc2occc2c1",
        "c1nccnc1",
        "c1ccc2ncccc2c1",
        "C1COCCN1",
        "C1CCSCC1",
        "c1nccs1",
    ]
    return [
        prefix + core
        for core in cores
        for prefix in ("", "C", "CC", "O", "N", "CO", "FC", "CC(=O)")
    ]

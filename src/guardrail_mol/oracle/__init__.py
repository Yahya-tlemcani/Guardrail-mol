"""Counted access to deterministic RDKit descriptors."""

from rdkit import Chem
from rdkit.Chem import Crippen, QED, rdMolDescriptors

PROPERTIES = ("qed", "logp", "tpsa")


class Oracle:
    """Compute one of the configured physical or heuristic descriptors."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, smiles: str, target: str = "qed") -> float | None:
        """Return the descriptor or None for invalid input."""
        functions = {"qed": QED.qed, "logp": Crippen.MolLogP, "tpsa": rdMolDescriptors.CalcTPSA}
        function = functions[target]
        self.calls += 1
        mol = Chem.MolFromSmiles(smiles)
        return float(function(mol)) if mol is not None and mol.GetNumAtoms() else None

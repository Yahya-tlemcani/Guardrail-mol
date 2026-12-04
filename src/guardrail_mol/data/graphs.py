"""RDKit atom and bond featurization for PyG."""

import torch
from rdkit import Chem
from torch_geometric.data import Data

HYBRID = ("S", "SP", "SP2", "SP3", "SP3D", "SP3D2")
BONDS = ("SINGLE", "DOUBLE", "TRIPLE", "AROMATIC")
NODE_DIM = 119 + 4 + len(HYBRID)
EDGE_DIM = len(BONDS) + 2


def graph(smiles: str) -> Data | None:
    """Return a molecular graph with bidirectional bond features."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        return None
    atoms = []
    for atom in mol.GetAtoms():
        atoms.append(
            [atom.GetAtomicNum() == number for number in range(119)]
            + [atom.GetDegree(), atom.GetFormalCharge(), atom.GetIsAromatic(), atom.GetTotalNumHs()]
            + [str(atom.GetHybridization()) == hybrid for hybrid in HYBRID]
        )
    edges = []
    features = []
    for bond in mol.GetBonds():
        start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges.extend([(start, end), (end, start)])
        feature = [str(bond.GetBondType()) == kind for kind in BONDS]
        feature.extend([bond.GetIsConjugated(), bond.IsInRing()])
        features.extend([feature, feature])
    return Data(
        x=torch.tensor(atoms, dtype=torch.float32),
        edge_index=torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T.contiguous(),
        edge_attr=torch.tensor(features, dtype=torch.float32).reshape(-1, EDGE_DIM),
    )

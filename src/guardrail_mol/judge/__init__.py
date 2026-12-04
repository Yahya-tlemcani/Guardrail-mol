"""Graph models and ensembles for descriptor regression."""

import copy

import numpy as np
import torch
from torch import nn
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv, GCNConv, GINEConv, global_add_pool

from guardrail_mol.data import Record
from guardrail_mol.data.graphs import EDGE_DIM, NODE_DIM, graph


class Judge(nn.Module):
    """Molecular graph regressor with configurable message passing."""

    def __init__(self, kind: str, width: int, depth: int) -> None:
        super().__init__()
        self.kind = kind
        self.embed = nn.Linear(NODE_DIM, width)
        self.layers = nn.ModuleList()
        for _ in range(depth):
            if kind == "GINE":
                mlp = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width))
                layer = GINEConv(mlp, edge_dim=EDGE_DIM)
            elif kind == "GCN":
                layer = GCNConv(width, width)
            elif kind == "GAT":
                layer = GATConv(width, width, edge_dim=EDGE_DIM)
            else:
                raise ValueError(kind)
            self.layers.append(layer)
        self.head = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, batch) -> torch.Tensor:
        """Predict one standardized value per graph."""
        x = self.embed(batch.x)
        for layer in self.layers:
            args = (batch.edge_attr,) if self.kind != "GCN" else ()
            x = x + layer(x, batch.edge_index, *args).relu()
        return self.head(global_add_pool(x, batch.batch)).flatten()


class Ensemble:
    """Aggregate independently trained judges on the original scale."""

    def __init__(self, members: list[Judge], center: float, scale: float, device: str) -> None:
        self.members = members
        self.center = center
        self.scale = scale
        self.device = device

    @torch.inference_mode()
    def predict(self, smiles: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Return prediction mean and population standard deviation."""
        graphs = [graph(s) for s in smiles]
        valid = [i for i, g in enumerate(graphs) if g is not None]
        mean, std = np.full(len(smiles), np.nan), np.full(len(smiles), np.nan)
        loader = DataLoader([graphs[i] for i in valid], batch_size=128)
        offset = 0
        for batch in loader:
            batch = batch.to(self.device)
            values = torch.stack([model(batch) for model in self.members]).cpu().numpy()
            indices = valid[offset : offset + values.shape[1]]
            mean[indices] = values.mean(0) * self.scale + self.center
            std[indices] = values.std(0) * self.scale
            offset += values.shape[1]
        return mean, std


def fit(
    train: list[Record], val: list[Record], kind: str, seeds: list[int], config: dict, device: str
) -> Ensemble:
    """Fit judges with train-only standardization and validation early stopping."""
    target = config["target"]
    labels = np.array([row.labels[target] for row in train])
    center, scale = float(labels.mean()), max(float(labels.std()), 1e-6)
    datasets = []
    for rows in (train, val):
        items = []
        for row in rows:
            item = graph(row.smiles)
            item.y = torch.tensor([(row.labels[target] - center) / scale], dtype=torch.float32)
            items.append(item)
        datasets.append(items)
    models = []
    for seed in seeds:
        torch.manual_seed(seed)
        model = Judge(kind, config["judge_width"], config["judge_depth"]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.001)
        train_loader = DataLoader(datasets[0], batch_size=64, shuffle=True)
        val_loader = DataLoader(datasets[1], batch_size=128)
        best, stale = float("inf"), 0
        for _ in range(config["judge_epochs"]):
            model.train()
            for batch in train_loader:
                batch = batch.to(device)
                loss = (model(batch) - batch.y).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            model.eval()
            with torch.inference_mode():
                error = sum((model(b.to(device)) - b.y).square().sum().item() for b in val_loader)
            if error < best:
                best, stale = error, 0
                state = copy.deepcopy(model.state_dict())
            else:
                stale += 1
                if stale >= 5:
                    break
        model.load_state_dict(state)
        models.append(model.eval())
    return Ensemble(models, center, scale, device)
